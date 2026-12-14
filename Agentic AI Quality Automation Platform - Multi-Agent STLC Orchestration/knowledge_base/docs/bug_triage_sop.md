# Bug Triage Standard Operating Procedure

## 1. Triage Meeting Cadence

Bug triage meetings occur daily during active test cycles and weekly during maintenance phases. Each meeting should not exceed 30 minutes.

## 2. Priority Classification Matrix

### Critical (P1)
- System crash or data loss
- Security vulnerability with active exploit potential
- Complete feature unavailability in production
- Response time: Immediate fix required, within 4 hours

### High (P2)
- Major feature broken with no workaround
- Performance degradation above 50% of baseline
- Data integrity issues affecting multiple users
- Response time: Fix within 24 hours

### Medium (P3)
- Feature broken but workaround exists
- UI/UX issues affecting user workflow
- Performance degradation between 20-50%
- Response time: Fix within current sprint

### Low (P4)
- Cosmetic issues
- Minor inconveniences
- Enhancement requests mislabeled as bugs
- Response time: Backlog for future sprint

## 3. Triage Decision Tree

1. **Reproducible?** If No -> Request more information, set to "Needs Info"
2. **Duplicate?** If Yes -> Link to original, close as duplicate
3. **In Scope?** If No -> Move to backlog or reject with reason
4. **Severity Assessment**: Use the priority matrix above
5. **Assignment**: Route to the team owning the affected component
6. **Sprint Fit**: Can it fit in the current sprint without destabilizing?

## 4. Escalation Rules

- Any P1 defect auto-escalates to Engineering Manager
- Three or more P2 defects in the same module trigger an architecture review
- Defects open longer than 2 sprints auto-escalate one priority level
- Customer-reported defects receive priority bump (+1 level)

## 5. Root Cause Categories

When closing a defect, classify the root cause:
- **Code Defect**: Logic error in implementation
- **Requirement Gap**: Missing or ambiguous requirement
- **Environment Issue**: Configuration or infrastructure problem
- **Data Issue**: Incorrect test data or data migration problem
- **Integration Defect**: Interface mismatch between components
- **Regression**: Previously working functionality broken by new code
