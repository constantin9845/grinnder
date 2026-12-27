#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>

// Single-worker thread pool for serialized async operations.
// Used for H2D and D2H transfer queues.
class ThreadPool {
public:
  ThreadPool();
  ~ThreadPool();
  // tag: id returned by the synchronize() call that waits for this task.
  template <class F> void run(F &&f, int64_t tag = -1);
  // Waits for the oldest task not waited for yet (one task per call) and
  // returns its tag; -1 if there is none.
  int64_t synchronize();

private:
  bool stop;
  std::mutex mutex;
  std::thread worker;
  std::condition_variable condition;
  std::queue<std::pair<std::future<void>, int64_t>> results;
  std::queue<std::function<void()>> tasks;
};

inline ThreadPool::ThreadPool() : stop(false) {
  worker = std::thread([this] {
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(this->mutex);
        this->condition.wait(
            lock, [this] { return this->stop || !this->tasks.empty(); });
        if (this->stop && this->tasks.empty())
          return;
        task = std::move(this->tasks.front());
        this->tasks.pop();
      }
      task();
    }
  });
}

inline ThreadPool::~ThreadPool() {
  {
    std::unique_lock<std::mutex> lock(mutex);
    stop = true;
  }
  condition.notify_all();
  worker.join();
}

template <class F> void ThreadPool::run(F &&f, int64_t tag) {
  auto task = std::make_shared<std::packaged_task<void()>>(
      std::bind(std::forward<F>(f)));
  results.emplace(task->get_future(), tag);
  {
    std::unique_lock<std::mutex> lock(mutex);
    tasks.emplace([task]() { (*task)(); });
  }
  condition.notify_one();
}

inline int64_t ThreadPool::synchronize() {
  if (results.empty())
    return -1;
  const int64_t tag = results.front().second;
  results.front().first.get();
  results.pop();
  return tag;
}
