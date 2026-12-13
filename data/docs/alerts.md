# Alerts

## Threshold alerts
A threshold alert fires when a metric goes above or below a fixed value, for example when daily sign-ups drop below 50.

## Anomaly alerts
Anomaly alerts compare a metric with its own history over the previous 4 weeks and fire when the value is unusual for that day of the week. Sensitivity can be set to low, medium or high; high sends more alerts.

## How often alerts run
Alerts are checked every hour. An alert that has fired will not fire again for the same metric for 24 hours unless it recovers first.

## Notification channels
Alerts can notify by email or Slack on every plan. PagerDuty notifications are only available on Enterprise.

## Limits per plan
Starter workspaces can have 3 active alerts, Growth workspaces 50, and Enterprise workspaces an unlimited number.

## Snoozing
Any alert can be snoozed for up to 7 days, for example during a planned launch or a holiday.
