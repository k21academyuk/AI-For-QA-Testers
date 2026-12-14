# Synthetic Test Data Generation Guide

## 1. Why Synthetic Data for QA?

Production data cannot be used in test environments due to:
- **Privacy regulations** (GDPR, HIPAA, CCPA) prohibit using real personal data
- **Data volume**: Production datasets are too large for test environments
- **Edge cases**: Real data rarely contains the exact edge cases you need to test
- **Reproducibility**: Tests need deterministic data that produces the same results every run

Synthetic data solves all four: it's privacy-safe, controlled in size, can include any edge case, and is deterministic when seeded.

## 2. Data Generation Strategies

### Schema-Aware Generation
Read the database schema (tables, columns, types, constraints) and generate data that respects:
- Data types (varchar, integer, decimal, timestamp, boolean)
- Constraints (NOT NULL, UNIQUE, CHECK, foreign keys)
- Business rules (age > 0, email format, phone format)

### Distribution-Matched Generation
Production data has non-uniform distributions. Good synthetic data mirrors this:
- 70% of orders might be from returning customers
- 85% of transactions are under $100
- 90% of users are in 5 countries
- Peak traffic occurs between 10am-2pm and 7pm-9pm

### Relationship-Preserving Generation
In relational databases, synthetic data must maintain referential integrity:
1. Generate parent records first (users, products, categories)
2. Generate child records referencing valid parent IDs (orders, reviews, cart items)
3. Generate junction table records for many-to-many relationships

## 3. Tools for Synthetic Data Generation

| Tool | Type | Best For |
|------|------|----------|
| Faker (Python) | Library | Names, addresses, emails, phone numbers |
| Mimesis (Python) | Library | High-performance data generation |
| Gretel.ai | Cloud Service | AI-generated data matching real distributions |
| Mostly AI | Cloud Service | Privacy-safe synthetic data from real schemas |
| Databricks Synthetic | Platform | Large-scale synthetic data pipelines |
| SDV (Synthetic Data Vault) | Library | Statistical modeling of tabular data |

## 4. Synthetic Data for Specific Test Types

### Load Testing Data
- Generate millions of records with realistic distributions
- Include hot spots (popular products, frequent users) to test caching
- Vary data sizes to test pagination and memory handling

### Security Testing Data
- Include SQL injection payloads in string fields
- Generate XSS vectors in user-generated content fields
- Create boundary-breaking values (very long strings, special characters)
- Include Unicode edge cases (zero-width joiners, RTL characters, emoji)

### Integration Testing Data
- Generate data that spans multiple services (user in service A, order in service B)
- Include data that triggers error conditions in downstream services
- Create timestamp sequences that test eventual consistency scenarios

## 5. AI-Powered Test Data Generation

Modern QA platforms use LLMs to generate contextually realistic test data:
- **Scenario generation**: "Generate 50 test scenarios for a payment gateway handling international transactions"
- **Data augmentation**: Given a small sample of real data patterns, generate thousands of similar records
- **Edge case discovery**: LLMs can identify edge cases humans might miss by reasoning about the system under test
- **Domain-specific data**: Generate medically accurate test records, financially valid transactions, or legally compliant documents
