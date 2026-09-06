# Idea Dump: Potential Implementations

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




