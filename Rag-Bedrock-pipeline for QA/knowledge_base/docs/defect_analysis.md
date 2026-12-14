# Defect Analysis Knowledge Base

## 1. Root Cause Analysis Methods

### 5 Whys
Ask "why" five times to drill from symptom to root cause. Example:
- Why did the payment fail? The API returned a timeout.
- Why did the API timeout? The database query took 30 seconds.
- Why was the query slow? A missing index on the transactions table.
- Why was the index missing? It was dropped during the last migration.
- Why did the migration drop it? The migration script had no index preservation check.
Root cause: Migration scripts lack index validation checks.

### Fishbone (Ishikawa) Diagram
Categorize potential causes into branches: Code, Environment, Data, Process, People, Tools. Each branch gets specific suspected causes. This visual method works well in triage meetings to systematically consider all categories.

### Fault Tree Analysis
Start with the undesired event at the top. Work downward with AND/OR gates to map all possible combinations of conditions that could cause it. Used for safety-critical systems where you need to identify all failure paths.

## 2. Common Defect Categories in Software Testing

| Category | % of Total Defects (Industry Avg) | Example |
|----------|----------------------------------|---------|
| Logic Errors | 25-30% | Wrong calculation, incorrect condition |
| Data Handling | 20-25% | Null pointer, type mismatch, encoding |
| Integration | 15-20% | API contract mismatch, timeout handling |
| UI/UX | 10-15% | Layout broken, accessibility violation |
| Performance | 5-10% | Memory leak, slow query, N+1 problem |
| Security | 5-8% | Injection, auth bypass, data exposure |
| Configuration | 3-5% | Wrong environment variable, missing config |

## 3. Defect Prediction with AI/ML

Modern QA teams use machine learning to predict where defects will appear:
- **Code churn analysis**: Files changed frequently in recent sprints have higher defect probability
- **Complexity metrics**: Cyclomatic complexity, coupling, and cohesion scores predict defect density
- **Historical patterns**: Modules with past defects are more likely to have future defects
- **Commit pattern analysis**: Large commits, Friday commits, and commits near deadlines correlate with higher defect rates
- **NLP on bug reports**: Classify and cluster incoming bug reports to identify systemic issues

## 4. Defect Leakage Analysis

Defect leakage = defects found in production that should have been caught in testing.

Calculate: (Production Defects / Total Defects Found) x 100

Healthy target: Below 5% leakage rate. Above 10% signals a testing process gap.

When leakage is high, analyze:
- Were the leaked defects in areas covered by test cases?
- Were the test cases executed?
- Were the test cases adequate (did they cover the specific scenario)?
- Was the feature tested in a production-like environment?
