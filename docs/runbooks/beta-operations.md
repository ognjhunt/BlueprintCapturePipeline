# Beta operations

What an operator does on the control-plane host. Everything goes through the
operator door ([`../OPERATOR_DOOR.md`](../OPERATOR_DOOR.md)); a request kind is
deploy, unit, hold, release-hold, door-upgrade or purge-experiment-folder.

- Deploy a merged commit: a door deploy request.
- Stop or start a unit: a door unit request. A hold keeps a timer stopped across
  deploys until it expires; `blueprint-operator-door-hold-sweep` removes
  expired holds.
- A capture that must go: the site withdraws it, and
  `blueprint-website-withdrawal-deletion` deletes it. Deleting anything else
  that was retained needs the owner's approval first
  (`blueprint-owner-approved-deletion-plan`, then `blueprint-owner-approved-deletion`).
- Capacity, disk and storage: [`control-plane-capacity.md`](control-plane-capacity.md).
- Billing: [`provider-billing-audit-retention.md`](provider-billing-audit-retention.md).
- Release retention: [`task-evaluation-release-retention.md`](task-evaluation-release-retention.md).
- Break-glass: [`break-glass.md`](break-glass.md).
- Incidents: [`beta-ops-incident-response.md`](beta-ops-incident-response.md).
