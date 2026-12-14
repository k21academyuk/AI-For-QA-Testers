# Regression Testing Strategy

## 1. Regression Test Selection

Not all tests need to run every time. Use risk-based selection:

### Full Regression
- Trigger: Major release, platform upgrade, database migration
- Scope: All test cases across all modules
- Frequency: Once per release cycle (typically bi-weekly)

### Targeted Regression
- Trigger: Feature branch merge, hotfix deployment
- Scope: Affected module + directly dependent modules
- Frequency: Per merge request

### Smoke Regression
- Trigger: Every deployment to any environment
- Scope: Top 20 critical user journeys
- Frequency: Multiple times daily

## 2. Impact Analysis for Regression Scope

When a code change occurs:
1. Identify changed files and their module ownership
2. Map module dependencies (use architectural dependency graph)
3. Select test cases covering changed modules
4. Add test cases for downstream dependent modules
5. Always include smoke suite regardless of change scope

## 3. Regression Suite Maintenance

- Remove tests for deprecated features within the sprint they are removed
- Add new regression tests for every production defect (defect-driven testing)
- Review and prune the full suite quarterly
- Tag tests by risk level (critical, high, medium, low) for selective execution

## 4. Automated Regression Metrics

Track these metrics to measure regression health:
- **Suite execution time**: Target under 45 minutes for full suite
- **Pass rate**: Target 98%+ (investigate anything below 95%)
- **Flaky test rate**: Target under 2% of total suite
- **Defect escape rate**: Bugs reaching production that regression should have caught

## 5. Regression in CI/CD Pipeline

```
PR Created -> Lint + Unit Tests (2 min)
PR Approved -> Targeted Regression (15 min)
Merge to main -> Full Regression (45 min)
Deploy to staging -> Smoke Suite (5 min)
Deploy to prod -> Smoke Suite + Synthetic Monitoring (5 min)
```
