"""最终查询的通用条件核对提示；范围是否正确由模型判断。"""

SQL_SCOPE_GUIDANCE = (
    "Before submitting, compare the current question's explicit conditions with this exact SQL, "
    "not an earlier probe. For each condition, identify its schema-backed column/value and the "
    "predicate or join that enforces it. Resolve missing field documentation with schema/value "
    "tools and returned continuations. A database label, a table purpose, or a few sample rows "
    "do not prove all rows satisfy a condition. Keep the scope in every aggregate, denominator, "
    "subquery and rewritten query; retain deliberate differences the question requests. "
    "If a condition seems redundant, verify it against complete documented scope or a targeted "
    "data probe; do not assume it. If a requested condition cannot be grounded, report the missing "
    "information instead of submitting a broader answer or adding a caveat. Execution success "
    "only verifies that the SQL runs; it does not establish that its population matches the question."
)
