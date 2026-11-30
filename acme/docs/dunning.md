---
title: Dunning rules
owner: Billing
location: github.com/acme/billing/dunning.yaml
---

# Dunning rules
Failed card payments retry on days 1, 3, 5 and 7. After the fourth failure we email the account owner and move the workspace to read-only on day 14.
