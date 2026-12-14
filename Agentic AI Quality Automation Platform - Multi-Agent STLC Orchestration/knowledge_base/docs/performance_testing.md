# Performance Testing Guide

## 1. Performance Test Types

### Load Testing
- Simulate expected user load to verify system handles normal traffic
- Gradually ramp up users to expected peak
- Measure response times, throughput, and error rates

### Stress Testing
- Push beyond expected load to find breaking points
- Identify how the system degrades under extreme conditions
- Verify recovery behavior when load reduces

### Soak (Endurance) Testing
- Run sustained load over extended periods (4-24 hours)
- Detect memory leaks, connection pool exhaustion, log file growth
- Verify system stability over time

### Spike Testing
- Sudden burst of traffic from baseline to peak
- Verify auto-scaling triggers and response times
- Measure recovery time after spike subsides

## 2. Performance Benchmarks

| Metric | Target | Critical Threshold |
|--------|--------|--------------------|
| Response Time (p50) | < 200ms | > 500ms |
| Response Time (p95) | < 500ms | > 2000ms |
| Response Time (p99) | < 1000ms | > 5000ms |
| Throughput | > 1000 req/s | < 500 req/s |
| Error Rate | < 0.1% | > 1% |
| CPU Utilization | < 70% | > 90% |
| Memory Utilization | < 75% | > 90% |

## 3. Tools

- **JMeter**: Traditional load testing, protocol-level
- **k6**: Developer-friendly, JavaScript-based, CI/CD native
- **Locust**: Python-based, distributed load testing
- **Gatling**: Scala-based, high-performance simulations
- **Artillery**: Node.js-based, YAML-driven test definitions

## 4. Performance Test in CI/CD

- Run lightweight performance benchmarks on every PR
- Full load tests run nightly or before major releases
- Compare results against baseline automatically
- Block deployment if p95 response time regresses by more than 20%
