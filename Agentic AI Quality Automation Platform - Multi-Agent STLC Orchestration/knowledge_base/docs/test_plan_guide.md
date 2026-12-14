# Test Plan Guide — Enterprise STLC Standard

## 1. Test Plan Structure

A test plan is the master document governing testing activities for a release. It must include:

- **Scope**: What features/modules are in-scope and out-of-scope
- **Test Strategy**: The approach (risk-based, requirement-based, exploratory)
- **Entry Criteria**: Conditions that must be met before testing starts (e.g., build deployed to QA, smoke tests passing)
- **Exit Criteria**: Conditions to stop testing (e.g., 95% pass rate, zero P1/P2 open defects)
- **Resource Allocation**: Team members, roles, environments
- **Schedule**: Milestones and deadlines per test phase
- **Risk Register**: Identified risks and mitigation strategies

## 2. Test Types Covered

| Test Type | When | Owner |
|-----------|------|-------|
| Unit Tests | Development phase | Developers |
| Integration Tests | Post-merge | Dev + QA |
| System Tests | QA phase | QA Team |
| Regression Tests | Every release | QA Automation |
| UAT | Pre-release | Business Analysts |
| Performance Tests | Load testing phase | Performance Team |
| Security Tests | Pre-production | Security Team |

## 3. Defect Management

Defects follow the lifecycle: New -> Assigned -> In Progress -> Fixed -> Verified -> Closed.

Rejected defects must have documented rejection reasons. Reopened defects escalate priority by one level automatically.

## 4. Test Environment Strategy

- **DEV**: Developer sandbox, unstable
- **QA**: Dedicated testing environment, refreshed weekly
- **STAGING**: Mirror of production, used for final validation
- **PROD**: Live environment, smoke tests only post-deployment

## 5. Metrics and Reporting

Key metrics tracked per release cycle:
- Test execution rate (tests run per day)
- Defect discovery rate
- Defect leakage rate (defects found in production)
- Test automation coverage percentage
- Mean time to detect (MTTD)
- Mean time to resolve (MTTR)
