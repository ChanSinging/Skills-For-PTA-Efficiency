// Standalone harness for the NPUStoreExchange per-store sequence counter fix
// (torch_npu/csrc/distributed/symm_mem/NPUSymmetricMemoryUtils.hpp, T-052 /
// pytorch#196082).
//
// Why this exists: the in-tree NPU test (test/distributed/shmem/test_shmem.py)
// needs the CANN SHMEM runtime (libshmem.so), which is absent on this host, so
// it skips. This harness exercises the exact header logic without NPU/SHMEM:
// each "rank" is a thread owning one NPUStoreExchange (mirrors the per-process
// static instances), and the process groups are shared in-process FakeStore
// objects (mirrors the c10d store reachable from every rank).
//
// Scenarios (argv[1]):
//   strict-subgroup : ranks {0,1} rendezvous on a 2-rank subgroup store, then
//                     all 3 ranks rendezvous on the world store.
//                     pre-fix : the subgroup rendezvous advances the process
//                               counter on ranks 0/1 only -> world keys
//                               prefix/1/* vs prefix/0/* -> deadlock
//                     post-fix: per-store counters -> all use prefix/0/* -> ok
//   overlap         : {0,1} and {1,2} subgroup rendezvous (rank 1 in both),
//                     then the world; same key-mismatch class pre-fix.
//   repeat          : the world twice, no subgroup. Both revisions must pass;
//                     guards against a counter that never advances.
//
// The header under test is selected with -I (old dir vs new dir).
//
// Build (see build_and_run.sh in this directory):
//   g++ -std=c++17 -O2 -pthread -D_GLIBCXX_USE_CXX11_ABI=1 \
//       -I<torch>/include -I<torch>/include/torch/csrc/api/include \
//       -I<header dir> test_npu_store_exchange.cpp -o harness \
//       -L<torch>/lib -ltorch_cpu -lc10 -ltorch -Wl,-rpath,<torch>/lib
//
// Run:  timeout 30 ./harness <scenario>     (exit 0 = PASS, 1 = FAIL)

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <torch/csrc/distributed/c10d/Store.hpp>

#include "NPUSymmetricMemoryUtils.hpp"

using c10::intrusive_ptr;
using c10d::Store;
using c10d::symmetric_memory::NPUStoreExchange;

namespace {

// In-process stand-in for the c10d store every rank of a process group can
// reach (TCPStore in production). Thread-safe; wait() has a wall-clock
// deadline so a key mismatch fails loudly instead of hanging forever.
class FakeStore : public Store {
 public:
  void set(const std::string& key, const std::vector<uint8_t>& value) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      kv_[key] = value;
    }
    cv_.notify_all();
  }

  std::vector<uint8_t> get(const std::string& key) override {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = kv_.find(key);
    return it == kv_.end() ? std::vector<uint8_t>{} : it->second;
  }

  int64_t add(const std::string& key, int64_t value) override {
    std::lock_guard<std::mutex> lock(mutex_);
    int64_t& slot = counters_[key];
    slot += value;
    cv_.notify_all();
    return slot;
  }

  bool deleteKey(const std::string& key) override {
    std::lock_guard<std::mutex> lock(mutex_);
    return kv_.erase(key) > 0;
  }

  bool check(const std::vector<std::string>& keys) override {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& key : keys) {
      if (!kv_.count(key) && !counters_.count(key)) {
        return false;
      }
    }
    return true;
  }

  int64_t getNumKeys() override {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<int64_t>(kv_.size() + counters_.size());
  }

  // The old header's all_gather calls wait(keys) with the 300s default, which
  // would make the expected pre-fix mismatch look like a 5-minute hang; use a
  // short deadline so key desync fails loudly and quickly. Passing scenarios
  // complete in microseconds, so this never trips spuriously.
  void wait(const std::vector<std::string>& keys) override {
    wait(keys, std::chrono::seconds(10));
  }

  void wait(const std::vector<std::string>& keys, const std::chrono::milliseconds& timeout) override {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    std::unique_lock<std::mutex> lock(mutex_);
    const bool ready = cv_.wait_until(lock, deadline, [&] {
      for (const auto& key : keys) {
        if (!kv_.count(key) && !counters_.count(key)) {
          return false;
        }
      }
      return true;
    });
    if (!ready) {
      throw std::runtime_error("FakeStore::wait timed out for key(s): " + keys.front());
    }
  }

  intrusive_ptr<Store> clone() override {
    throw std::runtime_error("FakeStore::clone not supported");
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  std::unordered_map<std::string, std::vector<uint8_t>> kv_;
  std::unordered_map<std::string, int64_t> counters_;
};

int local_rank_of(const std::vector<int>& members, int rank) {
  for (size_t i = 0; i < members.size(); ++i) {
    if (members[i] == rank) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

struct RankResult {
  bool ok = true;
  std::string error;
};

// Every rank-thread runs this. Stores/objects are shared via lambdas.
class Scenario {
 public:
  explicit Scenario(const std::string& name) : name_(name) {
    world_ = c10::make_intrusive<FakeStore>();
    sub_ab_ = c10::make_intrusive<FakeStore>();
    sub_bc_ = c10::make_intrusive<FakeStore>();
  }

  int run() {
    std::vector<RankResult> results(kWorld);
    std::vector<std::thread> threads;
    for (int r = 0; r < kWorld; ++r) {
      threads.emplace_back([this, r, &results]() {
        try {
          rank_body(r);
        } catch (const std::exception& e) {
          results[r].ok = false;
          results[r].error = e.what();
        }
      });
    }
    for (auto& t : threads) {
      t.join();
    }

    bool ok = true;
    for (int r = 0; r < kWorld; ++r) {
      if (!results[r].ok) {
        ok = false;
        std::printf("rank %d FAILED: %s\n", r, results[r].error.c_str());
      }
    }
    std::printf("%s scenario=%s\n", ok ? "PASS" : "FAIL", name_.c_str());
    return ok ? 0 : 1;
  }

 private:
  void check_values(const char* what, int rank, const std::vector<int64_t>& got,
                    const std::vector<int>& members, int64_t base) {
    if (got.size() != members.size()) {
      throw std::runtime_error(std::string(what) + ": wrong result size");
    }
    for (size_t i = 0; i < members.size(); ++i) {
      const int64_t expected = base + members[i];
      if (got[i] != expected) {
        throw std::runtime_error(
            std::string(what) + ": rank " + std::to_string(rank) + " slot " + std::to_string(i) +
            " = " + std::to_string(got[i]) + ", expected " + std::to_string(expected));
      }
    }
  }

  void rank_body(int rank) {
    // One exchange per rank-process, mirroring the static process instances
    // ("NPUSHMEMSymmetricMemory" in the real code).
    NPUStoreExchange exchange("NPUSHMEMSymmetricMemory");

    if (name_ == "strict-subgroup") {
      if (rank == 0 || rank == 1) {
        auto vals = exchange.all_gather(sub_ab_, local_rank_of(kAB, rank), (int)kAB.size(), (int64_t)rank);
        check_values("subgroup[0,1]", rank, vals, kAB, 0);
      }
    } else if (name_ == "overlap") {
      if (rank == 0 || rank == 1) {
        auto vals = exchange.all_gather(sub_ab_, local_rank_of(kAB, rank), (int)kAB.size(), (int64_t)rank);
        check_values("subgroup[0,1]", rank, vals, kAB, 0);
      }
      if (rank == 1 || rank == 2) {
        auto vals = exchange.all_gather(sub_bc_, local_rank_of(kBC, rank), (int)kBC.size(), (int64_t)rank);
        check_values("subgroup[1,2]", rank, vals, kBC, 0);
      }
    } else if (name_ != "repeat") {
      throw std::runtime_error("unknown scenario: " + name_);
    }

    // World rendezvous; value = 100 + rank so slots stay distinguishable from
    // the subgroup phase.
    auto world_vals = exchange.all_gather(world_, rank, kWorld, (int64_t)rank + 100);
    std::vector<int> all(kWorld);
    for (int r = 0; r < kWorld; ++r) {
      all[r] = r;
    }
    check_values("world", rank, world_vals, all, 100);

    if (name_ == "repeat") {
      auto again = exchange.all_gather(world_, rank, kWorld, (int64_t)rank + 200);
      check_values("world(2nd)", rank, again, all, 200);
    }
  }

  static constexpr int kWorld = 3;
  const std::vector<int> kAB{0, 1};
  const std::vector<int> kBC{1, 2};

  std::string name_;
  intrusive_ptr<Store> world_;
  intrusive_ptr<Store> sub_ab_;
  intrusive_ptr<Store> sub_bc_;
};

} // namespace

int main(int argc, char** argv) {
  const std::string scenario = argc > 1 ? argv[1] : "strict-subgroup";
  try {
    return Scenario(scenario).run();
  } catch (const std::exception& e) {
    std::printf("HARNESS ERROR: %s\n", e.what());
    return 2;
  }
}
