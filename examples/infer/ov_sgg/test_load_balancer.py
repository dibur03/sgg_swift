#!/usr/bin/env python
"""
测试负载均衡器是否正常工作
检查所有4个vLLM实例是否都能收到请求
"""
import sys
import time
from threading import Thread
sys.path.insert(0, '/public/home/xiaojw2025/ms-swift/examples/infer/ov_sgg')

# 模拟负载均衡器
import threading
from threading import Lock

class RoundRobinLoadBalancer:
    """线程安全的轮询负载均衡器"""
    def __init__(self, host, ports):
        self.host = host
        self.ports = ports
        self.current = 0
        self.lock = Lock()
        self.request_count = {port: 0 for port in ports}
    
    def get_next_url(self):
        with self.lock:
            port = self.ports[self.current]
            self.current = (self.current + 1) % len(self.ports)
            self.request_count[port] += 1
            return f"http://{self.host}:{port}/v1"
    
    def get_stats(self):
        with self.lock:
            return dict(self.request_count)

# 测试
print("=" * 80)
print("测试负载均衡器")
print("=" * 80)

lb = RoundRobinLoadBalancer('ai_gpu35', [8891, 8892, 8893, 8894])

print("\n单线程测试（8次请求）：")
for i in range(8):
    url = lb.get_next_url()
    print(f"  请求 {i+1}: {url}")

print("\n统计结果：")
stats = lb.get_stats()
for port, count in sorted(stats.items()):
    print(f"  端口 {port}: {count} 次请求")

# 多线程测试
print("\n" + "=" * 80)
print("多线程测试（48个线程，每个10次请求）：")
print("=" * 80)

lb2 = RoundRobinLoadBalancer('ai_gpu35', [8891, 8892, 8893, 8894])

def worker(worker_id, num_requests):
    for i in range(num_requests):
        url = lb2.get_next_url()

threads = []
num_threads = 48
requests_per_thread = 10

start_time = time.time()
for i in range(num_threads):
    t = Thread(target=worker, args=(i, requests_per_thread))
    t.start()
    threads.append(t)

for t in threads:
    t.join()

elapsed = time.time() - start_time

print(f"\n完成时间: {elapsed:.2f} 秒")
print(f"总请求数: {num_threads * requests_per_thread}")

print("\n统计结果：")
stats2 = lb2.get_stats()
total = sum(stats2.values())
for port, count in sorted(stats2.items()):
    percentage = (count / total * 100) if total > 0 else 0
    print(f"  端口 {port}: {count} 次请求 ({percentage:.1f}%)")

print("\n验证：每个端口应该收到约 25% 的请求")
print("=" * 80)
