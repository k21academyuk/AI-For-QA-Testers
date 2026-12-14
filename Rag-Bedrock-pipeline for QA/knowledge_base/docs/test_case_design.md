# Test Case Design Patterns

## 1. Equivalence Partitioning
Divide input data into valid and invalid partitions. Test one value from each partition instead of exhaustively testing every value. For example, an age field accepting 18-65 creates three partitions: below 18 (invalid), 18-65 (valid), above 65 (invalid). Select one representative value from each.

## 2. Boundary Value Analysis
Test at the exact boundaries of input ranges. Bugs cluster at boundaries more than at mid-range values. For the age field 18-65, test: 17, 18, 19, 64, 65, 66. Include both sides of each boundary (just below, at, just above).

## 3. Decision Table Testing
When business logic has multiple conditions and rules, build a decision table. Each column is a unique combination of conditions; each row is the expected action. This catches missing or conflicting rules that narrative test cases often miss.

## 4. State Transition Testing
Model the system as a finite state machine. Test valid transitions, invalid transitions, and sequences of transitions. For an order system: Draft -> Submitted -> Approved -> Fulfilled -> Closed. Also test: can a Closed order go back to Draft? (It shouldn't.)

## 5. Pairwise (Combinatorial) Testing
When multiple parameters interact, testing all combinations is impractical. Pairwise testing covers every pair of parameter values at least once, reducing the test count from thousands to dozens. Tools: PICT (Microsoft), AllPairs.

## 6. Error Guessing
Experienced testers guess where defects are likely based on past experience. Common targets: null inputs, empty strings, special characters, concurrent operations, boundary crossings, and recently changed code. This is not a formal technique but a valuable complement to structured approaches.

## 7. Synthetic Test Data Generation Patterns
When generating test data for QA, follow these principles:
- **Realistic distribution**: Test data should mirror production data distributions, not uniform random values
- **Edge cases**: Include nulls, empty values, Unicode, very long strings, negative numbers, dates at year boundaries
- **Referential integrity**: Generated data must maintain FK relationships across tables
- **PII compliance**: Never use real customer data; generate synthetic equivalents using libraries like Faker
- **Deterministic seeds**: Use seeded random generators so test data is reproducible across runs
