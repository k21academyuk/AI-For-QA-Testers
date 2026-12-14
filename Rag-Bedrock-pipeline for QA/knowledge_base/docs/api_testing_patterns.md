# API Testing Patterns

## 1. REST API Test Categories

### Functional Tests
- Verify each endpoint returns correct status codes (200, 201, 400, 401, 403, 404, 500)
- Validate response body schema matches the API contract (use JSON Schema validation)
- Test CRUD operations: Create, Read, Update, Delete for each resource
- Test query parameters, pagination, filtering, and sorting
- Verify error responses include meaningful error messages and codes

### Contract Tests
- Validate API responses against OpenAPI/Swagger specifications
- Use consumer-driven contract testing (Pact) between services
- Verify backward compatibility when API versions change
- Test that required fields are enforced and optional fields are truly optional

### Security Tests
- Authentication: Test with valid, expired, and missing tokens
- Authorization: Test role-based access (admin vs user vs guest)
- Injection: SQL injection, NoSQL injection, command injection in parameters
- Rate limiting: Verify rate limits are enforced and return 429
- CORS: Verify only allowed origins can make requests

### Performance Tests
- Measure response time under normal load (target p95 < 500ms)
- Test concurrent requests to identify bottlenecks
- Verify pagination works efficiently for large datasets
- Test file upload/download endpoints with various file sizes

## 2. API Test Data Strategies

### Synthetic Data for API Testing
Generate test payloads that cover:
- **Happy path**: Valid data that should succeed
- **Boundary values**: Min/max lengths, empty strings, Unicode characters
- **Invalid types**: String where number expected, nested objects where flat expected
- **Missing fields**: Each required field omitted one at a time
- **Null handling**: Explicit null vs missing field vs empty string

### Test Data Generation Example (Python)
```python
from faker import Faker
fake = Faker()

def generate_user_payload(valid=True):
    if valid:
        return {
            "name": fake.name(),
            "email": fake.email(),
            "age": fake.random_int(min=18, max=99),
            "phone": fake.phone_number()
        }
    else:
        # Invalid payload - missing required email
        return {"name": fake.name(), "age": -1}
```

## 3. API Test Automation Frameworks

| Framework | Language | Best For |
|-----------|----------|----------|
| pytest + requests | Python | Flexible API testing with fixtures |
| RestAssured | Java | Enterprise Java API testing |
| Postman/Newman | JavaScript | Quick API testing and CI integration |
| Karate | Java | BDD-style API test automation |
| Supertest | JavaScript | Node.js API testing |
| Hurl | Rust | Plain text HTTP test definitions |
