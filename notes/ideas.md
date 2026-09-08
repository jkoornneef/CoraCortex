# Idea Dump: Potential Implementations

* Much of this ties into a calendar and todo system. See: notes\calendar-todo-system.md


## Travel Planning

* Automate the process of gathering necessary information for a trip/meeting/event
* Provide a document with essential documents, such as:
	+ Boarding passes
	+ Hotel confirmation numbers
	+ Other relevant documents
* Offer suggestions for missing parts, such as:
	+ Hotel reservations
	+ Driving route planning
	+ Reminders and checklists for timely preparation
* Break down long drives into manageable segments, including:
	+ Estimated arrival times
	+ Suitable accommodations along the way
	+ Rest stop suggestions
	+ Fuel and food stop planning
* Personalize recommendations based on previous trips and user preferences
* Provide access to relevant information, such as:
	+ Web-based resources (e.g. pit-stop guides)
	+ User's past trip experiences (e.g. stored in OneNote)
    + an interesting source of information for the USA is https://www.pit-stop-app.com/guide

## Medication Planning

* Keep a record of medications needed and refills
* Set reminders for medication refills, such as:
	+ 2 weeks before refill is needed
* Tie medication planning into trip planning, ensuring that:
	+ Necessary medications are accounted for
	+ Reminders are set appropriately to avoid conflicts with travel plans
* Schedule refills to avoid conflicts with travel periods or shortly after travel

## How do we support Google Docs?

* We can integrate with Google Docs using the Google Docs API to create, read, and update documents programmatically.
* Authentication will be required using OAuth 2.0 to access the user's Google Docs.
* We can implement features such as:
	+ Creating new documents based on templates or user input
	+ Reading and extracting content from existing documents
	+ Updating documents with new information or edits
	+ Managing document permissions and sharing settings
* This api should be shared with other plugins. GMail integration required same.
* We can also support where google docs is synched to the system drive, allowing offline access and local file management.
* We should support both online and offline modes for Google Docs integration.

## Plugins should be able to call an LLM

* Plugins should have the ability to interact with the LLM for various tasks, such as:
	+ Generating content based on user input or context
	+ Summarizing information from documents or web sources
	+ Performing question-answering tasks
	+ Conducting sentiment analysis or other NLP tasks
* The system should provide a standardized API for plugins to call the LLM, ensuring consistent authentication, rate limiting, and error handling.
* Plugins should be able to specify the model type (we have the concept already), prompt, and any relevant parameters when making LLM calls.
* Responses from the LLM should be structured and include metadata, such as token usage and confidence scores, to facilitate downstream processing by plugins.

## Browser favorites and history

* Keep a record of browser favorites/bookmarks for quick access to frequently visited sites.
* We should be able to get that from the browser, either through direct integration or by importing browser data files.
* Maintain a history of visited websites to facilitate retrieval of past information.
* Provide search and filtering capabilities for both favorites and history.
* Integrate with the system's knowledge base to link relevant web resources with local notes and documents.
* allow for a 'blacklist' of websites (or webesite types?)that should be excluded from history and favorites.

## Receipt Management

* If a receipt is ingested, recognize and extract key information such as date, amount, vendor, and category.
* Keep a record of receipts for purchases, travel expenses, and other transactions.
* Support both digital and scanned paper receipts.
* Integrate with the system's knowledge base to link receipts with related notes, documents, and trips.
* Provide search and filtering capabilities for easy retrieval of past receipts.

## Email Management
* Keep a record of incoming and outgoing emails for easy reference.
* Support integration with popular email providers (e.g., Gmail, Outlook) for seamless synchronization.
* Provide search and filtering capabilities for efficient email retrieval.
* Allow linking emails to related notes, documents, and tasks within the system's knowledge base.
* Enable tagging and categorization of emails for better organization.
* Support both online and offline access to emails, with local caching for offline use.
* This is not necessarily a bot to reply to your email for you; it primarily focuses on email management and organization within the system.

## Calendar Management

* Keep a record of events, appointments, and reminders for easy reference.
* Support integration with popular calendar providers (e.g., Google Calendar, Outlook) for seamless synchronization.
* Provide search and filtering capabilities for efficient event retrieval.
* Allow linking calendar events to related notes, documents, and tasks within the system's knowledge base.
* Enable tagging and categorization of events for better organization.
* Support both online and offline access to calendar events, with local caching for offline use.
* Provide notifications and reminders for upcoming events, both online and offline.

## Personal To-Do Management

* Keep a record of personal tasks and to-dos for easy reference.
* Support integration with popular task management providers (e.g., Todoist, Microsoft To Do) for seamless synchronization.
* Provide search and filtering capabilities for efficient task retrieval.
* Allow linking tasks to related notes, documents, and calendar events within the system's knowledge base.
* Enable tagging and categorization of tasks for better organization.
* Support both online and offline access to tasks, with local caching for offline use.
* Provide notifications and reminders for upcoming tasks, both online and offline.

## Decision logs

 * Capture your own notes on "why I chose X over Y" to avoid re-deciding the same decisions in the future.
 * Support linking decision logs to related notes, documents, and tasks within the system's knowledge base/wiki.

## Financial Management

* Keep a record of income, expenses, and other financial transactions for easy reference.
* Support integration with popular financial management providers (e.g., Mint, YNAB) for seamless synchronization.
* Provide search and filtering capabilities for efficient financial data retrieval.
* Allow linking financial records to related notes, documents, and tasks within the system's knowledge base.
* Enable tagging and categorization of financial records for better organization.
* Support both online and offline access to financial records, with local caching for offline use.
* Provide notifications and reminders for upcoming financial obligations, both online and offline.
* Track stocks and mutual funds for investment management and portfolio tracking. 
* Not day trading. No real-time trading features. No suggestions or advice for buying or selling securities.
* This is getting much further down the pipe, we must build trust first.

## Document and Warranty Expiration Management

* Keep a record of important documents and warranties for easy reference.
* Driver's license, passport, insurance → proactive reminders before expiration.
* Provide notifications and reminders for upcoming document and warranty expirations, both online and offline.

## Grocery intelligence

* You provide a list of item in your fridge/freezer/shelves.
* Keep up-to-date (we used 1 pepper today)
* Recipe suggestions, and maybe your recipes stored in the system's knowledge base
* What can we make tomorrow based on current inventory and saved recipes.
* Add reminder to defrost items in advance if in freezer.

## Another LLM level

* We have several levels of LLM integration, ranging from basic text generation to advanced contextual understanding and decision support.
* We should also either rank them for trust, or have a medium and high level trust model.
* What can I cook today is an example of a query that would not require the high trust model.
* How are my investments performing is an example of a query that would require the medium-high trust model.
* Processing your new passport number is an example of a query that would require the high trust model.

## Coupons / Sales

* Keep a record of available coupons and their expiration dates for easy reference.
* Provide notifications and reminders for upcoming coupon expirations, both online and offline.
* Most likely email link.  
* "I got an email from Store X, remind me to pick up the eggs before they go off sale."