"""Digest of a robot configuration binding, without its spend and release fields."""


def configuration_binding_digest(binding):
    from .decision_evidence_contracts import canonical_digest
    return canonical_digest({k:v for k,v in binding.items() if k not in {
        'expected_production_commit', 'project_spend_reconciliation', 'project_spend_current_path',
        'project_spend_observed_at_epoch'}})
