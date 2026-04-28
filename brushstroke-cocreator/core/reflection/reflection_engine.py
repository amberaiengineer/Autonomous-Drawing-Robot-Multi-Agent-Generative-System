from core.reflection.edit_planner import plan_edit_actions
from core.reflection.error_decomposition import decompose_error


def reflect_on_candidate(feedback: str) -> dict[str, list[str]]:
    issues = decompose_error(feedback)
    actions = plan_edit_actions(issues)
    return {"issues": issues, "actions": actions}
