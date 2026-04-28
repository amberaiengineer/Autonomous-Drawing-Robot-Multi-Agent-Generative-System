def plan_edit_actions(issues: list[str]) -> list[str]:
    return [f"adjust:{issue.lower()}" for issue in issues]
