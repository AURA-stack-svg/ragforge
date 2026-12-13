# Users, roles and access

## Roles
A workspace has four roles: Owner, Admin, Member and Viewer. Viewers can look at dashboards but cannot create or edit charts. Members can create charts and dashboards. Admins can also manage users, destinations and API keys.

## The workspace owner
Each workspace has exactly one Owner. Only the Owner can delete the workspace or change the billing plan. Ownership can be transferred to an Admin from Settings > Members; the previous Owner then becomes an Admin.

## Two-factor authentication
Users can turn on two-factor authentication with any authenticator app that supports TOTP codes. On the Growth and Enterprise plans, Admins can require two-factor authentication for everyone in the workspace.

## User provisioning
Enterprise workspaces can provision and remove users automatically with SCIM from Okta or Microsoft Entra ID. When a user is removed in the identity provider, their Lumen access ends within 15 minutes.

## Sessions
Browser sessions end after 12 hours of inactivity. Admins can sign out every active session of a user from the Members page.

## Audit log
Enterprise workspaces have an audit log that records logins, permission changes, exports and API key changes. Audit log entries are kept for one year.
