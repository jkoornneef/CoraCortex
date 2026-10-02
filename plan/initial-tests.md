# CoraCortex Manual Test Plan

This document provides a step-by-step manual testing guide for verifying all major CoraCortex features. Each test section includes setup steps, actions to perform, and verification criteria.

### Changelog

- **2026-10-02**: Added Tests 21–24 for the Shopping Coordinator orchestrator: the
  reference multi-turn conversation, browser escalation (opt-in, launches
  Chromium), robustness under LLM/network failure, and
  `config/orchestrator_plugins.json` handling. Added troubleshooting entries
  for shopping activation, unverified prices, and unexpected browser launches.
- **2026-09-20**: Updated Tests 5 and 9 for timezone-aware calendar overhaul. All calendar events now store UTC with IANA timezone metadata. UI includes date/time pickers and timezone dropdowns. Auto-refresh fix for page reload (F5). Added timezone display verification.

---

## How the Knowledge Base Tab Works

Directories are **not** auto-created or auto-registered. You register folders explicitly via the Knowledge Base tab.

- **To add a folder:** type the path in the **Folder** textbox, pick a **Source Type**, and click **Add and Index**.
- **To re-index:** select the folder in the **Managed folder** dropdown and click **Refresh** or **Force Refresh**.
- **Overlap rules:** You cannot add a sub-folder of an already-registered dir, or a parent of one. The add action will fail with an error.

### Source Types

| Type | Use for |
|------|--------|
| `mixed` | General documents (Markdown, HTML, PDF, text) |
| `photo_album` | Photo directories — routes to Photo Album plugin (EXIF, companion .txt descriptions, context.md) |
| `music_collection` | Audio directories — routes to Music plugin (ID3/FLAC tags, folder hierarchy) |
| `onenote` | OneNote Markdown exports |
| `obsidian` | Obsidian vault directories |
| `google_docs` | Google Docs exports |
| `pdf` | PDF-only directories |

The source registry is persisted in `data/knowledge_sources.json` across restarts.

---

## Prerequisites

1. **Start Ollama** with required models:
   ```bash
   ollama pull mistral
   ollama pull neural-chat
   ```

2. **Start CoraCortex**:
   ```bash
   run_windows.bat
   ```

3. **Open the Gradio interface** at `http://127.0.0.1:7860`

4. **Clear any previous test data** (optional but recommended for clean testing):
   - Delete contents of `kb/` folder
   - Delete contents of `wiki/` folder
   - Delete contents of `data/` folder (except email_cache if needed)

---

## Test 1: RAG Ingestion with Single File

**Goal**: Verify that adding a single file to the knowledge base and querying it works correctly. Uses the RAG-first approach — personal sources are always searched before web.

### Setup

1. Create a `kb/` folder and copy a test file into it:
   ```bash
   mkdir kb
   copy samples\travel-aruba.md kb\
   ```

2. Open the Gradio interface at `http://127.0.0.1:7860` and navigate to the **Knowledge Base** tab.

3. In the **Folder** textbox, type: `./kb`
4. In the **Source Type** dropdown, select `mixed`
5. Click **Add and Index**

6. Wait for ingestion to complete. Check terminal output for:
   - `✓ Processed travel-aruba.md into N chunks`
   - No error messages

### Test Actions

1. Navigate to the **Chat** tab.

2. Enter the following prompt:
   ```
   What are the key attractions in Aruba?
   ```

3. Wait for the response.

### Verification

- [ ] Response mentions specific Aruba attractions from the document (Eagle Beach, Arikok National Park, Oranjestad, Flamingo Beach)
- [ ] Response includes a citation marker (e.g., `[1:0]` or similar evidence ID)
- [ ] Terminal shows `Found 1 documents and 0 wiki pages`
- [ ] Terminal shows `ActionPlan: intent=question` (no tool errors)
- [ ] If RAG results are light, response includes: "*I can also search the web for more information if you'd like.*"
- [ ] No error messages in terminal

### Expected Response

The response should reference information from `.\test-data\kb`, such as:
- Eagle Beach — rated among world's best beaches
- Arikok National Park — covers 20% of the island
- Oranjestad — Dutch colonial architecture
- Flamingo Beach — famous resident flamingos
- Travel tips: best time Dec–Apr, USD accepted, English widely spoken

> **Note:** With the RAG-first approach, personal questions like this should get `search_type=document_search`. If the classifier chooses `hybrid`, web search runs but won't affect the RAG answer. Web search uses the `ddgs` package (installed in the venv).

---

## Test 2: Image Ingestion and Search (Photo Album Plugin)

**Goal**: Verify that image files are ingested via the Photo Album plugin with EXIF extraction, companion descriptions, and context files.

### Setup

1. Use the sample photos directory (already has images + context + companion descriptions):
   ```bash
   dir samples\test-photos
   ```
   Should contain:
   - `photo_butterfly.jpg` — butterfly photo
   - `photo_landscape.jpg` — landscape photo
   - `Sunset-Filter - P4214310.JPG` — sunset photo
   - `Sunset-Filter - P4214310.txt` — companion description for the sunset
   - `context.txt` — folder-level context ("Photos from summer and winter vacations")

2. Register via the **Knowledge Base** tab:
   - In the **Folder** textbox, type: `.\test-data\test-photos`
   - In the **Source Type** dropdown, select **`photo_album`**
   - Click **Add and Index**

3. Verify terminal output:
   - `✓ Processed photo_butterfly.jpg (via photo_album)` — LLM description generated
   - `✓ Processed photo_landscape.jpg (via photo_album)` — LLM description generated
   - `✓ Processed Sunset-Filter - P4214310.JPG (via photo_album)` — companion .txt used
   - `✓ Processed context.txt` (generic extraction — falls through to mixed)
   - `↳ Skipping companion file: Sunset-Filter - P4214310.txt` (already embedded in image)

> **Indexed Files should be 4** (3 images + context.txt). The companion `.txt` is NOT a separate entry — its content is already embedded in the sunset image's markdown via `find_companion_description()`.

> **Note:** The Photo Album plugin only processes image files (jpg, png, tiff). Non-image files (context.txt) fall through to generic text extraction and ARE kept as separate entries for directory-level queries.

> **Companion .txt behavior:** If a companion description exists (e.g. `P4214310.txt`), the plugin uses it instead of calling the LLM vision model — even when `describe_images=true` in config. The companion file itself is skipped during indexing to avoid duplicate RAG entries.

> **LLM vision:** When `describe_images=true` and no companion .txt exists, the LLM vision model is called. Look for `LLMImageDesc:` lines in the console output.

### Test Actions

1. Navigate to the **Chat** tab.

2. Enter the following prompt:
   ```
   What images are in the test-photos folder?
   ```

3. Wait for the response.

### Verification

- [ ] **Indexed Files = 4** in the Registered folders table (3 images + context.txt)
- [ ] Response mentions images from the folder (butterfly, landscape, sunset)
- [ ] Response mentions the folder context ("Photos from summer and winter vacations")
- [ ] If companion .txt exists (sunset), its description appears in the response
- [ ] Terminal shows `(via photo_album)` for image files
- [ ] Terminal shows `LLMImageDesc:` lines for images without companion .txt
- [ ] Terminal shows `↳ Skipping companion file:` for Sunset-Filter .txt
- [ ] No error messages in terminal

### Alternative Test (if vision model configured)

1. Remove the companion .txt for one photo, then Force Refresh
2. Ask: `Describe the butterfly image in the test-photos folder.`
3. Verify the LLM vision model generates a description (check terminal for `LLMImageDesc:` line)

---

## Test 3: Music Ingestion and Search (Music Collection Plugin)

**Goal**: Verify that audio files are ingested via the Music plugin with tag extraction and folder hierarchy metadata.

### Setup

1. Create a test music directory and add audio files:
   ```bash
   mkdir kb\test-music
   ```
   Copy 2-3 MP3/FLAC files with proper ID3 tags (title, artist, album).

2. Register via the **Knowledge Base** tab:
   - In the **Folder** textbox, type: `./kb/test-music`
   - In the **Source Type** dropdown, select **`music_collection`**
   - Click **Add and Index**

3. Verify terminal output:
   - `✓ Processed song.mp3 (via music)` for each audio file
   - Music plugin extracts ID3 tags, path metadata, and detects tag/path mismatches

> **Note:** The Music plugin only processes audio files (mp3, flac, m4a, aac, ogg, wma). Other files fall through to generic extraction.

### Test Actions

1. Navigate to the **Chat** tab.

2. Enter the following prompt:
   ```
   What songs are in the test-music folder?
   ```

3. Wait for the response.

### Verification

- [ ] Response lists the songs with their metadata (title, artist, album)
- [ ] Response includes file names and paths
- [ ] Terminal shows music plugin processing messages

### Alternative Test

1. Ask about specific metadata:
   ```
   What artist is featured in the test-music folder?
   ```

2. Verify the response correctly identifies the artist from ID3 tags.

---

## Test 4: Wiki Updates

**Goal**: Verify that the wiki system is being updated correctly.

### Setup

1. Auto-promote is enabled by default in `config/app.yaml`:
   ```yaml
   wiki:
     auto_promote:
       enabled: true
       min_confidence: 0.7
   ```

2. If not enabled, edit `config/app.yaml` to set `auto_promote.enabled: true` and restart.

### Test Actions

1. Navigate to the **Chat** tab.

2. Ask a question that should generate a wiki-worthy answer:
   ```
   Summarize the Aruba travel information from our knowledge base.
   ```

3. Wait for the response.

4. Check the `wiki/` folder:
   ```bash
   dir wiki\
   ```

5. Check `wiki/index.md` for new entries.

6. Check `wiki/log.md` for recent write operations.

### Verification

- [ ] Wiki folder contains updated files
- [ ] `wiki/index.md` lists any new pages
- [ ] `wiki/log.md` shows recent write operations with timestamps
- [ ] New wiki page contains summarized travel information
- [ ] Terminal shows `Wiki proposal raw LLM response: {...}` (raw JSON from LLM)
- [ ] Terminal shows `Wiki auto-promoted: <type>/<slug> (confidence=X.XX)`

### Manual Wiki Save Test

1. Ask a question in Chat.

2. Use the **Save Last Answer to Wiki** button (if available in UI).

3. Verify the wiki is updated immediately.

---

## Test 5: Skill Plugin Invocation (Calendar)

**Goal**: Verify that skill plugins are invoked correctly via LLM tool calling.

### Setup

1. Ensure the analysis model has tools enabled in `config/app.yaml`:
   ```yaml
   models:
     analysis:
       tools:
         enabled: true
   ```

2. Ensure calendar_ops skill is registered (it is always registered at startup; no specific console message appears at INFO level — this is a known gap, see below).

### Test Actions

1. Navigate to the **Chat** tab.

2. Enter the following prompt:
   ```
   Create a calendar event for tomorrow at 2pm called "Test Meeting"
   ```

3. Wait for the response.

4. Verify the event was created:
   - Check terminal output for tool call logs
   - Check the API endpoint: `http://127.0.0.1:8765/api/calendar`

### Verification

- [ ] Response confirms the event was created
- [ ] Terminal shows `ActionPlan: intent=action skills=['calendar_ops']`
- [ ] Terminal shows `✓ calendar_ops: executed from query` (Tier 2 extraction)
- [ ] Terminal shows `CalendarOpsSkill: extracted params: {...}`
- [ ] API endpoint returns the new event
- [ ] Event details match: summary="Test Meeting", time=tomorrow 2pm
- [ ] Event `timezone` field is present (defaults to `"UTC"`)

### Timezone-Aware Calendar Test

1. Create an event with a specific timezone:
   ```
   Create a calendar event for next Friday at 10am Pacific time called "LAX Flight"
   ```

2. Verify the event is stored with:
   - `timezone: "America/Los_Angeles"`
   - `start_time` stored as UTC ISO (e.g., `2026-10-15T17:00:00+00:00` for 10am PDT)

3. Verify display shows the event in the correct local time when viewed in the Calendar tab with different display timezones selected.

### Additional Calendar Tests

1. List events:
   ```
   What calendar events do I have this week?
   ```

2. Verify response lists existing events.

---

## Test 6: Skill Plugin Invocation (Todo)

**Goal**: Verify that todo skill plugins are invoked correctly.

### Test Actions

1. Navigate to the **Chat** tab.

2. Create a todo:
   ```
   Add a todo: "Buy groceries" with high priority
   ```

3. Wait for the response.

4. Verify the todo was created:
   - Check terminal output for tool call logs
   - Check the API endpoint: `http://127.0.0.1:8765/api/todos`

### Verification

- [ ] Response confirms the todo was created
- [ ] Terminal shows `ActionPlan: intent=action skills=['todo_ops']`
- [ ] Terminal shows `✓ todo_ops: executed with classifier params` (Tier 1)
- [ ] API endpoint returns the new todo
- [ ] Todo details match: title="Buy groceries", priority=high

### Additional Todo Tests

1. List todos:
   ```
   What are my open todos?
   ```

2. Mark a todo complete:
   ```
   Mark the "Buy groceries" todo as complete
   ```

---

## Test 7: Web Search Integration

**Goal**: Verify that web search is invoked when needed, and that the RAG-first approach works correctly.

### Test Actions

1. Navigate to the **Chat** tab.

2. Ask a question that requires web search:
   ```
   What is the current weather in New York City?
   ```

3. Wait for the response.

### Verification

- [ ] Terminal shows `ActionPlan: intent=question search=web_search` (or `hybrid`)
- [ ] Terminal shows web search results
- [ ] Response includes current weather information
- [ ] Response cites web search results if applicable

### RAG-First Test

1. Ask a personal question that might have light RAG results:
   ```
   What did we discuss about the kitchen renovation?
   ```

2. If RAG results are light, verify:
   - [ ] Response includes: "*I can also search the web for more information if you'd like.*"
   - [ ] Terminal shows `RAG results light; web search available as follow-up`

3. If you have `aggressive: true` in config, verify:
   - [ ] Terminal shows `RAG results light, searching web (aggressive mode)`
   - [ ] Web search is automatically performed

---

## Test 8: Email Communication (Optional)

**Goal**: Verify email channel integration (requires email configuration).

### Setup

1. Configure email in `config/app.yaml`:
   ```yaml
   email:
     account:
       imap_host: "imap.gmail.com"
       imap_username: "your-email@gmail.com"
       imap_password: "your-app-password"
       smtp_host: "smtp.gmail.com"
       smtp_port: 587
       smtp_use_tls: true
   ```

2. Restart CoraCortex.

### Test Actions

1. Send an email to the configured account with subject containing "Cora".

2. Wait for the email to be processed.

3. Check terminal output for email processing messages.

### Verification

- [ ] Terminal shows email received and processed
- [ ] Email content is ingested into RAG (if ingest mode enabled)
- [ ] Email triggers chat response (if chat mode enabled)

---

## Test 9: Web UI (Calendar & Tasks)

**Goal**: Verify the web UI for calendar and tasks, including timezone support and auto-refresh.

### Setup

1. Open the web UI at `http://127.0.0.1:8765` (or configured port).

2. Navigate to the Calendar & Tasks page.

### Test Actions

1. **Add a Todo**:
   - Click "Add Todo" button
   - Enter title: "Web UI Test Todo"
   - Select priority: Medium
   - Click Save

2. **Add a Calendar Event**:
   - Select an **Event timezone** (e.g., `America/Los_Angeles`)
   - Enter summary: "Web UI Test Event"
   - Set date/time using the datetime pickers
   - Click Save

3. **Verify Persistence**:
   - Refresh the page (F5)
   - Verify todos and events still appear (auto-refresh populates within 5 seconds)

4. **Timezone Display Test**:
   - Change the **Display timezone** dropdown to a different timezone
   - Verify event times update to reflect the selected display timezone
   - Create an event in one timezone, verify it displays correctly when switching display tz

5. **Cross-Timezone Event Test**:
   - Create an event at `14:30` in `America/Los_Angeles` timezone
   - Switch display to `Asia/Karachi` — should show `02:30` (next day)
   - Switch display to `America/New_York` — should show `17:30`

### Verification

- [ ] Todos can be created via UI
- [ ] Calendar events can be created via UI with timezone selection
- [ ] Events store timezone metadata (check via API: `GET /api/calendar` → `timezone` field)
- [ ] Todos can be marked complete
- [ ] Calendar events can be edited/deleted
- [ ] **Data persists after page refresh** (no need to click Refresh manually)
- [ ] **Display timezone dropdown** changes how event times are shown
- [ ] **Event timezone dropdown** determines what timezone the entered time is in
- [ ] **Browser timezone auto-detected** (Event timezone defaults to browser local)
- [ ] UI is responsive and dark-themed

### Auto-Refresh Verification

1. Open browser DevTools (F12) → Network tab
2. Refresh the page
3. Verify the calendar/tasks tabs populate automatically within ~5 seconds
4. Verify no stuck `queue/data` SSE connections (previous bug: empty responses from version-check timers)

### Gradio UI Calendar Tab Test

1. Open Gradio at `http://127.0.0.1:7860`
2. Navigate to the **Calendar** tab
3. Verify the **Display timezone** dropdown is present and defaults to local timezone
4. Verify the **Event timezone** dropdown is present
5. Verify the **Start** and **End** inputs are native date/time pickers (not plain text)
6. Create an event and verify it appears in the table with correct timezone-adjusted times
7. Switch the **Display timezone** dropdown and verify the table times update

---

## Test 10: Conversation Persistence

**Goal**: Verify that conversation history is persisted across sessions.

### Test Actions

1. Navigate to the **Chat** tab.

2. Send a message:
   ```
   Remember that my favorite color is blue.
   ```

3. Wait for the response.

4. Close the browser tab.

5. Reopen the Gradio interface.

6. Navigate to the **Chat** tab.

7. Ask:
   ```
   What is my favorite color?
   ```

### Verification

- [ ] Response correctly recalls "blue" from previous conversation
- [ ] Conversation history is maintained
- [ ] Multiple conversations can be managed (if conversation IDs supported)

---

## Test 11: Scheduled Rescans

**Goal**: Verify that scheduled rescans are working.

### Setup

1. Confirm the app has a scheduled rescan task in the tasks folder.
2. Verify the task is enabled and has a valid cron schedule.
3. Confirm the handler is `rescan-directory` and the parameters point to the correct knowledge-base directory.

### Test Actions

1. Add a file to the `test-data/kb` folder:
   ```bash
   copy samples\recipe-pasta.md test-data\kb\
   ```

2. Wait for the scheduled rescan interval (check config for timing).

3. Check terminal output for rescan messages.

### Verification

- [ ] Terminal shows scheduled rescan triggered
- [ ] New file is automatically discovered and ingested
- [ ] No manual intervention required

---

## Test 12: Error Handling and Logging

**Goal**: Verify that errors are handled gracefully and logged.

### Test Actions

1. Try to ingest a non-existent directory:
   ```
   (via UI) Process Directory: kb\nonexistent
   ```

2. Try to create a calendar event with invalid data:
   ```
   Create a calendar event with no title
   ```

3. Check the logs:
   ```bash
   dir data\*.log
   ```

### Verification

- [ ] Error messages are displayed in the UI (not crashes)
- [ ] Terminal shows error details with timestamps
- [ ] Log files contain error information
- [ ] Application continues running after errors

---

## Test 13: Health Check Endpoint

**Goal**: Verify the health check endpoint is working. This is running on a separate web server instance/port.

### Test Actions

1. Open a browser or use curl:
   ```bash
   curl http://127.0.0.1:8765/health
   ```

2. Check the response.

### Verification

- [ ] Response contains `"status": "ok"`
- [ ] Response includes `"uptime_seconds"`
- [ ] Response includes `"subsystems"` with status of each component

---

## Test 14: Tool Policy Enforcement

**Goal**: Verify that tool policies are enforced correctly.

### Setup

1. Check `ingestion_plugins.json` for tool restrictions.

2. Ensure some tools are disallowed for certain plugins.

### Test Actions

1. Ask a question that would normally trigger a disallowed tool.

2. Check terminal output for tool policy decisions.

### Verification

- [ ] Disallowed tools are not executed
- [ ] Terminal shows "tool disallowed" or similar messages
- [ ] Application continues functioning without errors

---

## Test 15: Multi-Provider LLM Support

**Goal**: Verify that different LLM providers can be used.

### Setup

1. Configure an alternative provider in `config/app.yaml`:
   ```yaml
   models:
     analysis:
       provider: "openai"
       model: "gpt-4o"
   ```

2. Set the API key environment variable:
   ```bash
   set OPENAI_API_KEY=your-key-here
   ```

3. Restart CoraCortex.

### Test Actions

1. Navigate to the **Chat** tab.

2. Ask a question:
   ```
   What is the capital of France?
   ```

3. Check terminal output for provider information.

### Verification

- [ ] Terminal shows OpenAI provider being used
- [ ] Response is generated correctly
- [ ] No errors related to provider configuration

---

## Test 16: Google Workspace Integration (Optional)

**Goal**: Verify Google Workspace sync (requires OAuth setup).

### Setup

1. Download OAuth2 client secrets from Google Cloud Console.

2. Save as `config/google_credentials.json`.

3. Enable in `config/app.yaml`:
   ```yaml
   google_workspace:
     enabled: true
     credentials_path: "config/google_credentials.json"
   ```

4. Restart CoraCortex and complete OAuth flow.

### Test Actions

1. Trigger a sync via the UI or API.

2. Check terminal output for sync messages.

3. Verify data appears in local stores.

### Verification

- [ ] OAuth flow completes successfully
- [ ] Calendar events sync from Google
- [ ] Tasks sync from Google
- [ ] Gmail messages are ingested (if enabled)
- [ ] Drive files are ingested (if enabled)

---

## Test 17: Microsoft Graph Integration (Optional)

**Goal**: Verify Microsoft Graph sync (requires app registration).

### Setup

1. Register an app at https://entra.microsoft.com.

2. Configure in `config/app.yaml`:
   ```yaml
   microsoft_graph:
     enabled: true
     client_id: "your-client-id"
   ```

3. Restart CoraCortex and complete OAuth flow.

### Test Actions

1. Trigger a sync via the UI or API.

2. Check terminal output for sync messages.

3. Verify data appears in local stores.

### Verification

- [ ] OAuth flow completes successfully
- [ ] Outlook Calendar events sync
- [ ] Microsoft To-Do tasks sync
- [ ] Outlook Mail is ingested (if enabled)
- [ ] OneDrive files are ingested (if enabled)

---

## Test 18: Vacation Planner Orchestrator

**Goal**: Verify the vacation planner orchestrator works end-to-end.

### Test Actions

1. Navigate to the **Chat** tab.

2. Start a vacation planning conversation:
   ```
   I want to plan a family cruise to the Caribbean for 2 weeks in January 2027.
   ```

3. Follow the conversation flow, providing details as prompted.

4. Check terminal output for orchestrator messages.

### Verification

- [ ] Orchestrator recognizes vacation planning intent
- [ ] Trip model is created with correct details
- [ ] Missing fields are prompted (destination, dates, etc.)
- [ ] Trip progresses through planning phases
- [ ] Final plan includes stops, activities, and logistics
- [ ] Calendar events and todos are created for the trip

---

## Test 19: Road Trip Planner Skill

**Goal**: Verify the road trip planner composite skill.

### Test Actions

1. Navigate to the **Chat** tab.

2. Start a road trip planning request:
   ```
   Plan a road trip from New York to Miami with overnight stops.
   ```

3. Follow the conversation flow.

4. Check terminal output for skill invocations.

### Verification

- [ ] Road trip planner skill is invoked
- [ ] Route is calculated with stops
- [ ] Rest stops, gas stations, and meal stops are suggested
- [ ] Overnight stays are recommended
- [ ] Calendar events are created for stops
- [ ] Todos are created for preparation tasks

---

## Test 20: End-to-End Workflow (Simple Trip Sequence)

**Goal**: Verify a complete workflow from ingestion to response to action.

### Setup

1. Create `kb/` and add the Aruba travel file:
   ```bash
   mkdir kb
   copy samples\travel-aruba.md kb\
   ```

2. Register `kb/` in the Knowledge Base tab (source type: `mixed`) and click **Add and Index**.

3. Verify ingestion: `✓ Processed travel-aruba.md into N chunks`

### Test Actions

1. **Ask about the trip**:
   ```
   What are the best beaches in Aruba?
   ```

2. **Get recommendations**:
   ```
   Based on the Aruba information, what should I pack?
   ```

3. **Create preparation tasks**:
   ```
   Create todos for Aruba trip preparation: check passport, book flights, pack sunscreen.
   ```

4. **Add calendar events**:
   ```
   Create calendar events for the Aruba trip: departure on Jan 15, return on Jan 29.
   ```

5. **Save to wiki**:
   ```
   Save the Aruba trip summary to the wiki.
   ```

### Verification

- [ ] RAG retrieves Aruba travel information
- [ ] Response includes beach recommendations from the document
- [ ] Packing list is generated based on the document context
- [ ] Three todos are created with correct titles
- [ ] Two calendar events are created with correct dates
- [ ] Wiki page is created with trip summary
- [ ] Terminal shows all tool calls and operations
- [ ] No errors throughout the workflow

---

## Test 21: Shopping Coordinator Orchestrator

**Goal**: Verify the shopping orchestrator conducts a multi-turn product research conversation for an item the user has not yet chosen.

### Background

Unlike the vacation planner, this orchestrator **discovers requirements as it goes**. It maintains a live set of requirements the LLM may extend at any turn, and it asks about at most two per turn. Phase is a pure function of the persisted data — there is no explicit "advance phase" step.

| Phase | What happens |
|-------|--------------|
| `understanding` | Identify the item and category, seed a category template |
| `compatibility` | Answer the template's hard requirements (PSU, size, OS…) |
| `budget` | Establish the ceiling; research the market price band |
| `preferences` | Open-ended attribute discovery (the distinguishing phase) |
| `candidate_discovery` | Search, fetch pages, extract products |
| `attribute_resolution` | Fill gaps the discovered products revealed |
| `shortlist` | Present a numbered markdown table |
| `recommendation` | Advise between the chosen candidates |
| `sourcing` | Find retailers and prices |
| `completed` | Terminal |

Only one orchestrator is active at a time — a shopping session suspends the vacation planner and vice versa.

### Setup

1. Confirm the orchestrator is enabled in `config/orchestrator_plugins.json`:
   ```json
   {
       "shopping_coordinator": {
           "enabled": true,
           "browser_enabled": false,
           "browser_idle_timeout": 120,
           "fetch_timeout": 20
       }
   }
   ```

2. **Note the default:** `browser_enabled` is `false`. Without it, price research is heavily limited — most retailer pages are JavaScript-rendered, so `httpx` returns a thin shell and prices render as "not verified". For this test run with the cheap path only, which is the safe default. See Test 22 for the browser path.

3. Check the startup log for:
   ```
   Registered orchestrator: shopping_coordinator
   ```

### Test Actions

1. Navigate to the **Chat** tab.

2. Open a shopping request:
   ```
   I need to buy a new graphics card for my computer
   ```

3. Answer whatever it asks. For the reference transcript, answer the compatibility questions first:
   ```
   windows 11, i7, 450 watt
   ```

4. Give a budget:
   ```
   under $1500
   ```

5. State a hard requirement of your own:
   ```
   Crossfire compatible
   ```

6. Let it research, then pick from the shortlist by number:
   ```
   1 and 3
   ```

7. Ask where to buy it:
   ```
   Where's the best place to buy it?
   ```

8. Check terminal output for orchestrator messages.

### Verification

- [ ] Orchestrator recognizes shopping intent without being asked
- [ ] Item name and category are captured ("graphics card", `graphics_card`)
- [ ] Compatibility questions are asked about template requirements (PSU wattage, form factor, length)
- [ ] A researched market price range is quoted back alongside the user's ceiling
- [ ] The budget is recorded as `budget_max`
- [ ] A user-stated requirement ("Crossfire compatible") is recorded as hard
- [ ] The same question is never asked twice
- [ ] A numbered shortlist appears as a markdown table, numbered 1..N in order
- [ ] Saying "1 and 3" resolves to the two products shown at those positions
- [ ] A single recommendation is given with reasoning tied to the stated constraints
- [ ] Retailer options are listed with a direct link each
- [ ] Session phase is persisted (`data/shopping.db`)

### Quick checks in the terminal

| What | Where |
|------|-------|
| Orchestrator registered | Startup log: `Registered orchestrator: shopping_coordinator` |
| Phase changes | Log lines showing the dispatched phase |
| Candidates extracted | `Extracted N product(s) from M page(s)` |
| Research audit trail | `sqlite3 data/shopping.db "select kind,query,result from shopping_research_log order by created_at desc limit 10;"` |
| Current session state | `sqlite3 data/shopping.db "select session_id,item_name,phase,status from shopping_sessions;"` |

---

## Test 22: Shopping Coordinator — Browser Escalation

**Goal**: Verify the Playwright fallback path, which is **off by default**.

### Background

CoraCortex fetches pages in two stages:

1. **`httpx`** — cheap and fast; correct for server-rendered pages.
2. **Browser (Playwright)** — only when the `httpx` response looks like a JavaScript shell.

Stage 2 launches a real Chromium process. On Windows that triggers a **visible permission prompt**, which is exactly why it is opt-in. Run this test deliberately; do not enable it casually.

### Setup

1. Install the Chromium binary (one-off):
   ```powershell
   .\.venv\Scripts\python.exe -m playwright install chromium
   ```

2. Enable browser escalation — either edit `config/orchestrator_plugins.json`:
   ```json
   "shopping_coordinator": { "browser_enabled": true }
   ```
   or set the env var for a single run, which ORs with the file setting:
   ```powershell
   $env:CORA_SHOPPING_ENABLE_BROWSER = '1'
   ```

3. Restart CoraCortex and confirm the startup log says:
   ```
   Shopping browser escalation ENABLED
   ```

### Test Actions

1. Start a fresh shopping conversation for a product page you know is JavaScript-rendered (a large retailer works well).

2. Let it reach candidate discovery.

3. Watch for the Chromium window to appear briefly while pages are fetched.

4. Leave the app idle for longer than `browser_idle_timeout` (default 120s) and confirm the browser closes on its own.

5. Turn escalation back off (`browser_enabled: false`, and clear the env var) before continuing with other tests.

### Verification

- [ ] `playwright install chromium` completes without error
- [ ] Startup log confirms browser escalation is enabled
- [ ] A browser process launches during candidate discovery
- [ ] Prices are verified more often than with the `httpx`-only path
- [ ] Log shows browser escalations (`Checked N page(s)` with a higher count)
- [ ] The browser auto-closes after the idle timeout
- [ ] With escalation off, **no** browser window ever appears

### Expected limitations

Amazon, Costco, and Walmart serve anti-bot challenges to headless browsers. Prices there are frequently unverifiable. This is expected behaviour, not a bug — the orchestrator must then:

- report "not verified" instead of inventing a price, and
- still return the product link.

Any price shown as verified should have literally appeared in the fetched page text. Spot-check one by opening the link yourself.

---

## Test 23: Shopping Coordinator — Robustness

**Goal**: Verify the orchestrator degrades gracefully rather than losing the session.

### Test Actions

1. Start a shopping conversation and answer at least one question, so a session exists.

2. **Stop Ollama mid-session.** Send another message.

3. Restart Ollama, then resume the conversation.

4. Say `never mind` mid-conversation.

5. Send a fresh request afterwards (`I actually need a new monitor`).

6. While a shopping session is active, start a vacation planning request.

7. Answer `both` to a shortlist of two or more, and answer an out-of-range number like `99`.

### Verification

- [ ] With Ollama stopped, the turn returns a polite message instead of an error
- [ ] The session survives the failure and resumes afterwards
- [ ] `never mind` closes the session cleanly with a confirming reply
- [ ] A new request after `never mind` starts a fresh session (no lockout)
- [ ] Activating the vacation planner suspends shopping rather than crashing
- [ ] `both` resolves to the first two shortlist entries
- [ ] An out-of-range number clamps to the shortlist instead of raising
- [ ] A malformed `orchestrator_plugins.json` still boots the app with defaults

---

## Test 24: Shopping Coordinator — Config

**Goal**: Verify the `orchestrator_plugins.json` switches take effect.

### Test Actions

1. Set `"enabled": false` in `config/orchestrator_plugins.json`, restart, and start a shopping request.

2. Set `"enabled": true` and `"browser_enabled": true`, restart, and confirm the startup log.

3. Set `"fetch_timeout": 5` and confirm slow retailer pages time out faster.

4. Corrupt the file (e.g. `{not json`), restart, and confirm the app still boots.

5. Rename the file away entirely, restart, and confirm the app still boots.

### Verification

- [ ] With `enabled: false`, the startup log says the orchestrator is disabled and shopping requests are handled by the normal pipeline instead
- [ ] With `enabled: false`, no shopping session is created
- [ ] With `browser_enabled: true`, the startup log confirms escalation is enabled
- [ ] `fetch_timeout` is respected
- [ ] A malformed config logs a warning and falls back to defaults
- [ ] A missing config logs an info line and falls back to defaults
- [ ] In every case the app boots rather than raising

---

## Troubleshooting

### Common Issues

1. **Ollama not running**:
   - Start Ollama: `ollama serve`
   - Verify models: `ollama list`

2. **Ingestion fails**:
   - Check file permissions
   - Verify file formats are supported
   - Check terminal for error messages

3. **Tool calls not working**:
   - Verify `tools.enabled: true` in model config for the `tools` route
   - Check `ingestion_plugins.json` for tool restrictions
   - Ensure skill plugins are registered
   - Intent must be `action` or `both` for tools to be invoked (not `question`)

4. **Wiki not updating**:
   - Verify `wiki.auto_promote.enabled: true` in config
   - Check confidence threshold (`min_confidence: 0.7`)
   - Terminal shows `Wiki proposal raw LLM response:` — check if LLM returned valid JSON
   - If "LLM returned invalid wiki proposal JSON" — the synthesis model may need tuning
   - If "Wiki proposal must cite known evidence IDs" — LLM inventing IDs; check evidence in terminal

5. **Web UI not accessible**:
   - Check port configuration in `config/app.yaml`
   - Verify no other service is using the port
   - Check firewall settings

6. **Web search not working**:
   - Verify `ddgs` is installed in the venv: `.venv\Scripts\pip.exe install ddgs`
   - Check `capabilities_plugins.web_search.enabled: true` in config/capabilities_plugins.yaml
   - For aggressive mode: set `capabilities_plugins.web_search.aggressive: true` in config/capabilities_plugins.yaml

7. **RAG results light but no web search offer**:
   - Verify `suggest_web_search: true` in the ActionPlan (check terminal logs)
   - Check that the classifier is returning `suggest_web_search: true` for the query

8. **Cannot add folder — overlap error**:
   - You cannot add a sub-folder of an already-registered dir (e.g. `kb/test-photos` when `kb` is registered)
   - You cannot add a parent of an already-registered dir (e.g. `kb` when `kb/test-photos` is registered)
   - Remove the conflicting entry first, then add the one you want

9. **Photo/Music plugin not processing files**:
   - Verify you selected the correct source type (`photo_album` or `music_collection`)
   - Non-matching files (e.g. .txt in a photo directory) are processed via generic extraction — this is expected
   - Check terminal for `(via photo_album)` or `(via music)` in the output

10. **Shopping orchestrator does not activate**:
    - Check `enabled: true` in `config/orchestrator_plugins.json`
    - Only one orchestrator is active at a time — an active vacation session
      suppresses shopping, and vice versa. Send `never mind` to close it.
    - Verify startup log shows `Registered orchestrator: shopping_coordinator`

11. **Shopping prices all show "not verified"**:
    - Most retailer pages are JavaScript-rendered; `httpx` alone returns a thin
      shell. This is the expected default (`browser_enabled: false`).
    - To enable, see Test 22 — note it launches a real browser.

12. **A browser window appeared unexpectedly**:
    - `browser_enabled` must be `false` and `CORA_SHOPPING_ENABLE_BROWSER` unset.
    - The setting is opt-in by design; Chromium prompts for permission on Windows.

13. **Shopping session seems stuck in one phase**:
    - Phase is inferred from data, so an unanswered hard requirement blocks
      progress. Answer the question, or say you do not care — a declined
      requirement stops blocking.
    - Inspect state: `sqlite3 data/shopping.db "select item_name,phase from shopping_sessions;"`

14. **Browser never launches when enabled**:
    - Install the binary: `.\.venv\Scripts\python.exe -m playwright install chromium`
    - Confirm the startup log says `Shopping browser escalation ENABLED`
### Log Files

- **Application logs**: `data/*.log`
- **Wiki log**: `wiki/log.md`
- **Terminal output**: Real-time messages during execution

---

## Test Results Template

| Test | Status | Notes |
|------|--------|-------|
| 1. RAG Single File | ☐ Pass ☐ Fail | |
| 2. Image Ingestion | ☐ Pass ☐ Fail ☐ Skip | |
| 3. Music Ingestion | ☐ Pass ☐ Fail ☐ Skip | |
| 4. Wiki Updates | ☐ Pass ☐ Fail | |
| 5. Calendar Skill | ☐ Pass ☐ Fail | |
| 6. Todo Skill | ☐ Pass ☐ Fail | |
| 7. Web Search | ☐ Pass ☐ Fail | |
| 8. Email (Optional) | ☐ Pass ☐ Fail ☐ Skip | |
| 9. Web UI | ☐ Pass ☐ Fail | |
| 10. Conversation Persistence | ☐ Pass ☐ Fail | |
| 11. Scheduled Rescans | ☐ Pass ☐ Fail | |
| 12. Error Handling | ☐ Pass ☐ Fail | |
| 13. Health Check | ☐ Pass ☐ Fail | |
| 14. Tool Policy | ☐ Pass ☐ Fail | |
| 15. Multi-Provider LLM | ☐ Pass ☐ Fail ☐ Skip | |
| 16. Google Workspace | ☐ Pass ☐ Fail ☐ Skip | |
| 17. Microsoft Graph | ☐ Pass ☐ Fail ☐ Skip | |
| 18. Vacation Planner | ☐ Pass ☐ Fail | |
| 19. Road Trip Planner | ☐ Pass ☐ Fail | |
| 20. End-to-End Workflow | ☐ Pass ☐ Fail | |
| 21. Shopping Coordinator | ☐ Pass ☐ Fail | |
| 22. Shopping Browser Escalation | ☐ Pass ☐ Fail ☐ Skip | |
| 23. Shopping Robustness | ☐ Pass ☐ Fail | |
| 24. Shopping Config | ☐ Pass ☐ Fail | |

---

## Notes

- Tests marked "Optional" require external service configuration
- Some tests may require specific file formats or content
- Check terminal output throughout for detailed debugging information
- Report issues with full terminal output and error messages
- Tests 21–24 cover the Shopping Coordinator. Test 22 launches a real browser
  and should only be run deliberately.
- The Shopping Coordinator is **not** covered by the automated suite for its
  network path. `pytest tests/test_shopping_coordinator.py` exercises the state
  machine, persistence, prompts, and degradation with injected doubles only.
