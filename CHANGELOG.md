# Changelog

## Unreleased

- A run that was submitted is no longer paid for twice when its result does not arrive. After a lost
  connection, a cancelled wait, a failed download or a file that could not be read, running the same
  node again used to create and charge a second task. It now goes back to the first one: a known task
  is collected without a new quote or upload, and an unanswered submission is sent again unchanged
  under its idempotency key. Applies to model nodes and **SpicyAPI Workflow Run**, until ComfyUI is
  restarted. Change an input such as the seed to start a new run. For a workflow whose submission was
  never answered, running it again usually gets the original run back, but a second charge cannot be
  ruled out; the error says to check the console logs first.
- Errors say what they mean for the charge: they name the task or workflow, or the idempotency key,
  and whether running the node again costs anything. **SpicyAPI Chat** says when an answer may have
  been charged, and names the task when it is known; it cannot be fetched again. When running the
  node again would only bring the same answer, the error starts with looking the run up in the
  console logs.
- A cached upload is sent again under a new key only after SpicyAPI itself refused the request. An
  HTTP 400 from a proxy in between no longer leads to a second task.
- A task whose result has expired or was deleted is reported as such.
- Clear advice for insufficient balance, spending limits, model, IP and region restrictions, and age
  confirmation, in chat as well. A refused download link is no longer described as a key problem.
- The first start with a key waits at most five seconds for the live model list. If it takes longer,
  ComfyUI starts with the bundled list, and the live one is saved for the next start.
- Publishing stops when the bundled model list is more than a week old.

## 0.1.7

- Automatically invalidate and re-upload cached reference images, videos, and audio when SpicyAPI
  rejects a cached `spicy://` reference asset as expired or already purged after use (for example
  when an account sets Uploaded Inputs retention to delete immediately after use). Works across
  media model nodes, managed workflows, and SpicyAPI Chat without requiring a ComfyUI restart.
- Added the `SpicyAPI Workflow Run` node for official managed multi-step workflow presets
  (`image-to-video-hd`, `image-to-4k-upscale`, `video-extend-hd`) and flagship example workflows.

## 0.1.6

- Settings are harder to change from outside the settings panel. Saving or removing the key and
  changing the spending limit now need a header the panel sends and, for saves, a JSON body, so
  another web page cannot change them even when ComfyUI runs with `--enable-cors-header`.
- New `SPICYAPI_LOCK_SETTINGS=1` turns those changes off entirely. Use it, together with
  `SPICY_API_KEY`, on a ComfyUI that other people can reach.
- A key is no longer saved unchecked when SpicyAPI cannot be reached; the key already in use stays
  in use and you are asked to try again.
- Thanks to Shiqiang Chen for reporting this responsibly.

## 0.1.5

- A key that cannot read the account balance is no longer reported as rejected. Saving a key checks
  it by reading the balance, so a valid key without the `read_balance` permission was turned away
  even though it could run models. Only an invalid key (HTTP 401) is refused now.

## 0.1.4

- Optional reference groups no longer force a connection. Nodes such as Wan 3.0 Reference to Video
  required at least one reference video and one reference audio even though the model accepts
  reference images alone; the first socket of an optional group is now optional too.

## 0.1.3

- Nodes for models that take no seed (Seedream, for example) get a local `seed` widget with
  **control after generate**. It is never sent to the model; set it to `randomize` or `increment`
  to get a new result each time you queue the same graph. It starts on `fixed`, so a repeated queue
  still reuses the last result instead of billing again.

## 0.1.2

- The registry package leaves out tests, maintainer scripts, screenshots and CI files
  (`.comfyignore`); they stay in the GitHub repository. No change to the nodes.

## 0.1.1

- Example workflows get real thumbnails in ComfyUI's template browser, and the LoRA example comes
  ready to run with an Apache-2.0 pixel-art LoRA.
- Every model node's description links to its page on spicyapi.ai (prices, examples, parameters).
- README screenshots of the settings panel, node search and a LoRA chain.

## 0.1.0

First release.

- One node per SpicyAPI image, video and audio model, generated from the live catalogue at
  startup (with a bundled snapshot for the first run before a key is set).
- Inputs follow each model's published schema: dropdowns, sliders, switches, image, video and
  audio sockets, growable groups for multi-reference models, and a LoRA socket.
- A price badge on every node, updated as the options change.
- Quote before every run, an optional per-run spending limit, and the charged amount on the node
  when it finishes.
- SpicyAPI Chat for text models, with image input, and SpicyAPI LoRA for stacking LoRA files.
- The API key is kept in the ComfyUI user folder, never in workflows or image metadata.
