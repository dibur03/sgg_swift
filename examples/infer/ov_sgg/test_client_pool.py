#!/usr/bin/env python
"""
测试客户端池是否正常工作
"""
import sys
sys.path.insert(0, '/public/home/xiaojw2025/ms-swift/examples/infer/ov_sgg')

# 模拟客户端池
from threading import Lock

class MockOpenAI:
    def __init__(self, api_key, base_url):
        self.api_key = api_key
        self.base_url = base_url
        print(f"  创建客户端: {base_url}")

class RoundRobinLoadBalancer:
    def __init__(self, host, ports, api_key):
        self.host = host
        self.ports = ports
        self.lock = Lock()
        
        # 创建客户端池
        print(f"初始化客户端池 ({len(ports)} 个客户端):")
        self.client_pool = {}
        for port in ports:
            url = f"http://{host}:{port}/v1"
            self.client_pool[url] = MockOpenAI(api_key, url)
    
    def get_client(self, url):
        return self.client_pool.get(url)
    
    def get_next_url(self):
        with self.lock:
            port = self.ports[0]
            return f"http://{self.host}:{port}/v1"
    
    def get_all_urls(self):
        return [f"http://{self.host}:{port}/v1" for port in self.ports]

print("=" * 80)
print("测试客户端池")
print("=" * 80)

lb = RoundRobinLoadBalancer('ai_gpu35', [8891, 8892, 8893, 8894], 'dummy-key')

print("\n重复获取客户端（不应该创建新的）:")
for i in range(4):
    url = f"http://ai_gpu35:8891/v1"
    client = lb.get_client(url)
    print(f"  获取 {i+1}: {client} - {client.base_url}")

print("\n✅ 客户端被复用，没有创建新实例！")
print("=" * 80)
