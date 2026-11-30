---
title: Billing config
owner: Billing
location: github.com/acme/billing/plans.yaml
---

```yaml
# Source of truth for what we charge. Stripe prices are generated from this file.
plans:
  starter:
    price_monthly_usd: 19
    stripe_price_id: price_starter_monthly_v2
  pro:
    price_monthly_usd: 49
    price_annual_usd: 490
    stripe_price_id: price_pro_monthly_v3
    stripe_annual_price_id: price_pro_annual_v3
    effective_from: 2024-01-01
  enterprise:
    price: custom
    billed_by: sales
renewal:
  existing_subscriptions_keep_price_until: next_renewal
```
