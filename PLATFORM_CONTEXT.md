# Fullshift platform context

Read [AGENTS.md](AGENTS.md) first. The shared section comes from the [pipeline source](https://github.com/ognjhunt/BlueprintCapturePipeline/tree/main/doctrine). Use its sync script to update all three repositories.

<!-- SHARED_PLATFORM_CONTEXT_START -->
## Fullshift service

Use the Fullshift pillars in the repository’s `VISION.md` for decisions across these repositories. Start with a business describing a repetitive job. What counts as finished? What changes between attempts? How fast must the work get done?

- **Website** — Check the job privately. Show relevant measured work, limits and indicative economics. When evidence is missing, explain the gap. A review request is separate from an order.
- **V2** — Keep one job record for the customer, installer and Fullshift. The customer owns the robot. Fullshift recommends a qualified setup, coordinates installation, supplies AI, checks results and manages improvements. Use the applicable offer and acceptance records for service terms.
- **Station** — Pair the local app with the assigned job. Preserve independent checks, local start and stop, recovery and the record of what was done. Verify the installed setup before treating a shift as accepted.
- **Video and evidence** — The upload bridge and pipeline support authorized footage. A job can be described without video. Keep the source, permissions, version, scope and withdrawal path with every derivative.

### Compatibility

Maintain existing agreements and recorded authorizations as signed. Older postings, introductions, company responses and simulation requests have their original permissions. They confer no permission to distribute a private job check or to expand an earlier service. Keep stored identifiers and consent versions intact. Preserve the distinction between an estimate, a demonstration and a verified physical outcome.

For older records, enforce the version of the posting and media terms each site accepted. Card-only consent permits only the redacted fields it covered. Keep video silent when required and limit viewing to authorized recipients. Never infer permission for new providers or disclose identity, contact information or an address from a post alone. Preserve both parties’ consent requirements for introductions, withdrawal handling and spending caps.

### How Capture Works

One capture path is in use (owner, 2026-11-11), when a site adds a video: a
person who works at the site films the job with their own smartphone camera
and uploads it in the browser, through the WebApp's job page. No capture app
is in use.
Nobody else films for a site: there are no outside capturers, no Fullshift
filming visits, no capturer marketplace and no capturer payouts.

The `BlueprintCapture` repository is kept for one reason: its cloud function
`extractFrames` still receives every website upload and writes the delivery
records the Pipeline starts from. The phone apps in that repository are not in
use. Documents and code that describe the app, capturers or payouts are
history, not current practice.

### Safeguards

- Protect identity, address, contacts and media. Require the applicable consent and respect withdrawal and retention. Only eligible privacy versions and provider terms allow processing by SpAItial.
- Preserve data rights, licensing, spend limits and paid-resource admission. Keep approvals for outreach, purchases and live operations separate.
- Fail closed on privacy, rights, spending and physical safety. For other intake gaps, flag what is missing and continue the safe parts. Do not invent results, approvals, customers or capabilities.
- Keep raw evidence and physical outcomes distinct from derived material. Fixtures and simulations cannot establish on-site readiness, safety or generalization. Preserve failures, uncertain results and all interventions.
<!-- SHARED_PLATFORM_CONTEXT_END -->
