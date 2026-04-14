// ─────────────────────────────────────────────────────────────────────────────
// KNOWLEDGE BASE
//
// These are the documents our RAG system knows about.
// In a real system this would be loaded from files, a database, or an API.
//
// LEARNING: Notice that these facts are specific, private, and recent —
// things the model cannot possibly know from training data.
// This is the ideal use case for RAG: grounding the model in your knowledge.
//
// The model, when asked about Acme Corp without RAG, will either:
//   a) Say it doesn't know (good)
//   b) Confabulate something plausible-sounding but wrong (bad — and common)
//
// With RAG, it answers from the actual documents.
// ─────────────────────────────────────────────────────────────────────────────

export const DOCUMENTS = [
  // Company overview
  `Acme Corp was founded in 2021 by Jana Novak and Pavel Svoboda in Prague, Czech Republic.
   The company started as a two-person consulting firm and grew to 47 employees by 2024.
   Jana Novak serves as CEO and Pavel Svoboda as CTO. The company is privately held.`,

  // Product
  `Acme Corp's main product is AcmeFlow — an automation platform for Czech and Slovak SMEs.
   AcmeFlow integrates with 120+ local business tools including Pohoda accounting software,
   Fakturoid, and Czech banking APIs. The platform processes over 2 million automations per day.
   Pricing starts at 2,900 CZK per month for the Starter plan.`,

  // Engineering
  `The AcmeFlow backend is written in Go and runs on Kubernetes on Hetzner Cloud.
   The frontend is a Next.js application. The team uses PostgreSQL for the primary database
   and Redis for job queues. The engineering team follows trunk-based development
   with automated deployments on every merge to main.`,

  // Recent news
  `In March 2026, Acme Corp raised a Series A round of 5 million EUR led by Credo Ventures,
   a Czech-Slovak venture capital firm. The funding will be used to expand into Poland and Hungary.
   The company expects to reach 100 employees by end of 2026.`,

  // Support policy
  `AcmeFlow offers support via email (support@acmecorp.cz) and a live chat widget in the app.
   Response time SLA: 4 business hours for paid plans, 48 hours for free plans.
   Enterprise customers get a dedicated Slack channel and a named account manager.
   Support is available Monday–Friday, 09:00–18:00 CET.`,

  // Refund policy
  `AcmeFlow subscriptions are billed monthly or annually. Monthly subscriptions can be cancelled
   at any time with effect from the end of the current billing period — no refunds are issued
   for partial months. Annual subscriptions are non-refundable after the first 14 days.
   The 14-day free trial requires no credit card.`,

  // Competitors
  `AcmeFlow's main competitors in the Czech market are Make.com (formerly Integromat),
   which is stronger on international integrations, and Zapier, which dominates English-speaking markets.
   AcmeFlow differentiates on Czech-specific integrations, local-language support,
   and pricing in CZK without currency conversion fees.`,

  // Team culture
  `Acme Corp operates on a hybrid model: employees are expected in the Prague office
   at Václavské náměstí 1 at least two days per week. The remaining days are remote.
   The company offers 25 days of paid leave, a 5,000 CZK monthly benefit budget (Benefit Plus),
   and stock options for all full-time employees after the Series A.`,
];
