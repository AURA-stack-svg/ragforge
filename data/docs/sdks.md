# SDK guide

## JavaScript tracker
The browser tracker batches events and sends them every 5 seconds or as soon as 20 events are queued, whichever comes first. If the page is closed, the remaining events are sent with the browser's sendBeacon API. The tracker stores an anonymous ID in a first-party cookie named lmn_aid that expires after one year.

## Identifying users
Call identify with your own user ID after a user logs in. Events sent before identify are linked to the same person through the anonymous ID, so a funnel that starts before sign-up still works. Call reset when a user logs out so the next person on the same device gets a new anonymous ID.

## Python SDK
Install the Python SDK with pip install lumen-analytics. It sends events from a background thread, so tracking calls never block a web request. Call flush before a script or serverless function exits, otherwise queued events can be lost.

## Node.js SDK
Install the Node.js SDK with npm install lumen-node. It queues up to 1,000 events in memory when the API cannot be reached and retries with exponential backoff. Events beyond the 1,000 event queue limit are dropped and a warning is logged.

## Go SDK
The Go SDK is published as the module github.com/lumen-analytics/lumen-go. It is safe to use from many goroutines at once. Close the client on shutdown to flush pending events.
