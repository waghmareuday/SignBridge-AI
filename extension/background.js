// background.js — SignBridge AI Service Worker
// Bridges messages between the YouTube content script and the sidepanel renderer.

// Open sidepanel when toolbar icon is clicked
chrome.sidePanel
  .setPanelBehavior({ openPanelOnActionClick: true })
  .catch(console.error);

// ── Message relay: content.js → sidepanel ──────────────────────────────────
// content.js sends: { type: 'FROM_BACKEND', payload: {...} }
// sidepanel renderer.js listens for these via chrome.runtime.onMessage

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === 'FROM_BACKEND') {
    // Broadcast to all extension pages (sidepanel will receive it)
    chrome.runtime.sendMessage(message).catch(() => {
      // Sidepanel may not be open — silently ignore
    });
  }
  // Allow synchronous response path to close
  return false;
});
