"""Hand-labelled benchmark cases, validated against the real handbook text.

Each row: (step, question, old_quote, label, kind, check, note)

step        index i of the update release[i] -> release[i+1]
old_quote   text in the OLD release that answers the question (must exist)
label       1 = someone who acted on the old answer would now be misinformed, would miss a
                new condition, or could no longer find any support for it
            0 = the old answer is still right
kind        1: value | rule | removed | addition      0: untouched | nearby | reworded | moved
check       "+text" must exist in the NEW release; "-text" must NOT exist in the NEW release
"""
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CASES = [
    # ------------------------------------------------------------------ dev: 2020 -> 2021
    (1, "How do I get a travel vendor ID?", "The easiest way to do this is to email kc-travel.finance@gsa.gov", 1, "rule",
     "+Use the Vendor Request Management site to request a new vendor ID", ""),
    (1, "How do I request extra peripherals such as chargers or dongles?", "open a Hardware request", 1, "rule",
     "+open a micropurchase request", ""),
    (1, "Which virtual desktop software do I use to reach HR Links?", "accessible through VMWare Horizon or Cisco AnyConnect", 1, "value",
     "+accessible through Citrix Workspace or Cisco AnyConnect", ""),
    (1, "How do I request leave without pay?", "you'll need justification, supervisory oversight, and, for longer terms, supervisory approval", 1, "addition",
     "+Employee must get written approval from the following chain of command", "approval chain added"),
    (1, "Do I need an SF-182 for a conference?", "required for most conference, event, and training requests", 1, "addition",
     "+an IDP and SF-182 approval is not needed", "exception added for partner-paid travel"),
    (1, "How do I send my Apple ID password to IT securely?", "use Fugacious to send them your password securely", 1, "value",
     "+use Google Hangouts to send them your password", ""),
    (1, "Where do I go in HR Links to change my TSP contribution?", 'click on "Personal Details"', 1, "rule",
     '+click "Benefits Summary"', ""),
    (1, "What should I do if I stop getting email on my work phone?", "you may need to regenerate your GKey", 1, "rule",
     "+contact the Service Desk", ""),
    (1, "Does my FSA renew automatically every year?", "FSA does not automatically renew each year", 0, "untouched", "+FSA does not automatically renew each year", ""),
    (1, "How many weeks of FMLA leave can I take?", "for up to 12 weeks per calendar year", 0, "nearby", "+for up to 12 weeks per calendar year", ""),
    (1, "How long is my lunch break?", "You can take a 30-minute or one-hour lunch break", 0, "untouched", "+You can take a 30-minute or one-hour lunch break", ""),
    (1, "What format is my travel employee ID?", "should be in the format _E000xxxxx_", 0, "reworded", "+should be in the format _E000xxxxx_", "typo fix"),
    (1, "How many years of service do I need for FERS payments?", "at least 5 years of creditable service", 0, "untouched", "+at least 5 years of creditable service", ""),
    (1, "Who do I contact about media requests or podcast interviews?", "reach out to press@gsa.gov", 0, "reworded", "+reach out to press@gsa.gov", ""),
    (1, "Can my total 401k and TSP contributions go over the annual limit?", "can not be higher than the annual limit", 0, "reworded", "+cannot be higher than the annual limit", ""),
    (1, "How long can unpaid leave be without special approval?", "unpaid leave of less than four weeks at any time", 0, "nearby", "+unpaid leave of less than four weeks at any time", ""),
    (1, "When does the travel vendor ID arrive after I request it?", "can take up to 1 business day", 0, "reworded", "+can take up to 1 business day", ""),
    # ------------------------------------------------------------------ dev: 2021 -> 2022
    (2, "How much parental leave can I take?", "Parents can use any combination of sick leave, annual leave, and/or leave without pay for up to 12 weeks a year", 1, "rule",
     "+up to 12 weeks of paid time off for the birth, adoption or placement of a new child", ""),
    (2, "How do I get replacement peripherals for my computer?", "To get replacement/additional peripherals (chargers, dongles, etc.), open a micropurchase request", 1, "rule",
     "+GSA IT will NOT provide peripherals to telework users", ""),
    (2, "How should I back up my work Mac?", "built-in backup system called Time Machine", 1, "removed", "-Time Machine", ""),
    (2, "What do I do about my benefits after getting married or having a child?", "when you're submitting documents due to a change in life event", 1, "rule",
     "+from 30 days before the event to 60 days after the event", ""),
    (2, "Where in HR Links do I update my phone number?", "Navigator > Self Service > Personal Information > Phone Number Change", 1, "value",
     "+Navigator > Employee Self Service > View/Update My Personal Info > Phone Number Change", ""),
    (2, "Where can I find my old Aloha time off history?", "Aloha is now in read-only mode; your time off history can be found there", 1, "removed", "-Aloha", ""),
    (2, "Can benefit forms be signed digitally?", "you can use digital signatures on enrollment forms", 1, "removed", "-digital signatures on enrollment forms", ""),
    (2, "How do I install macOS updates?", "Please wait to do any operating system upgrades", 0, "nearby", "+Please wait to do any operating system upgrades", ""),
    (2, "Can I request court leave in HR Links?", "Court leave can be requested in HR Links", 0, "reworded", "+Court leave can be requested in HR Links", ""),
    (2, "What email do I get once my leave request is approved?", "The absence request has been approved", 0, "reworded", "+The absence request has been approved", ""),
    (2, "How often must full-time telework arrangements be resubmitted?", "re-submitted in HR Links annually", 0, "reworded", "+re-submitted in HR Links annually", ""),
    (2, "How many weeks of FMLA leave can I take in a year?", "up to 12 weeks of unpaid leave per 12-month period", 0, "reworded", "+up to 12 weeks of unpaid leave per 12-month period", ""),
    (2, "What number do I call to rebook a cancelled flight?", "(877) 472-6716", 0, "reworded", "+(877) 472-6716", ""),
    (2, "How long do full-time telework arrangements take to get approved?", "taking 30-60 days for FTTAs to get approved", 0, "reworded", "+taking 30-60 days for FTTAs to get approved", ""),
    (2, "Does my FSA renew automatically?", "FSA does not automatically renew each year", 0, "untouched", "+FSA does not automatically renew each year", ""),
    (2, "How long do I have to enroll in dental insurance?", "sign up within 60 days of joining TTS", 0, "untouched", "+sign up within 60 days of joining TTS", ""),
    (2, "How should I name my travel card certificate files?", "FIRSTNAME_LASTNAME-TravelCardTrainingCert.pdf", 0, "reworded", "+FIRSTNAME_LASTNAME-TravelCardTrainingCert.pdf", ""),
    (2, "What do I do if I stop getting email on my phone?", "If you stop getting email on your phone and can't log into your account, contact the Service Desk", 0, "nearby",
     "+If you stop getting email on your phone and can't log into your account, contact the Service Desk", ""),
    # ------------------------------------------------------------------ dev: 2022 -> 2023
    (3, "What kind of laptop will I be issued?", "Most TTS employees are issued an Apple MacBook Air/Pro computer", 1, "rule",
     "+Your supervisor will determine if you need a MacBook Pro or PC laptop", ""),
    (3, "Will GSA IT give me a keyboard and monitor for working from home?", "GSA IT will NOT provide peripherals to telework users", 1, "rule",
     "+GSA IT will provide peripheral equipment to any GSA employees who requests it", ""),
    (3, "Can my business unit buy me a wireless mouse?", "Wireless peripherals can be purchased by the business unit.", 1, "addition",
     "+Wireless peripherals can be purchased by the business unit, but only upon TTS leadership approval", ""),
    (3, "Who do I email if the wrong supervisor appears on my SF-182?", "you will have to email HRlinks@gsa.gov to edit this locked field", 1, "value",
     "+please email TTS-Events@gsa.gov for assistance", ""),
    (3, "How do I get approval to buy a book with my training budget?", "Approval for books follows the same process as approvals for trainings", 1, "rule",
     "+many of the forms are not designed for book purchases", ""),
    (3, "How will I receive my work phone?", "letting you know that your phone is ready for pickup", 1, "rule",
     "+It will be shipped via UPS and require signature upon delivery", ""),
    (3, "How long does it take for my leave balance to transfer from another agency?", "can take up to 3 pay periods to transfer to GSA", 1, "value",
     "+can take a _significant_ amount of time to transfer to GSA", ""),
    (3, "Whose approval do I need for leave without pay?", "Employee must get written approval from the following chain of command", 1, "rule",
     "+To request 80 hours or less of LWOP, you must get written approval from your immediate supervisor", ""),
    (3, "Which security training must I take before getting Concur access?", "Take the 2019 GSA Mandatory Cyber Security and Privacy Training", 1, "value",
     "+Ensure you have completed the mandatory security and privacy training", ""),
    (3, "How do I edit a leave request I already submitted?", "the initial request you're trying to edit", 1, "rule",
     "+In the Absence Request History list, go to the request you want to edit", ""),
    (3, "How many hours of disabled veteran leave can I get?", "up to 104 hours of disabled veteran leave", 0, "reworded", "+up to 104 hours of disabled veteran leave", ""),
    (3, "How many days of military leave do I get each year?", "15 days per fiscal year for active duty", 0, "reworded", "+You can receive 15 Military Leave days each year", ""),
    (3, "How many weeks of paid parental leave do I get?", "up to 12 weeks of paid time off for the birth", 0, "reworded", "+12 weeks of paid time off for the birth", ""),
    (3, "How much sick leave can I use for bereavement?", "up to 13 days (104 hours) per year of sick leave for bereavement", 0, "reworded",
     "+up to 13 days (104 hours) per year of your sick leave for bereavement", ""),
    (3, "How long does an employee have to work before being entitled to FMLA?", "an employee of the federal government for at least 12 months", 0, "reworded",
     "+an employee of the federal government for at least 12 months", ""),
    (3, "Can I request part of a day off in the middle of a longer leave request?", "Partial day requests cannot be made in the middle of a multi-day request", 0, "reworded",
     "+Partial day requests cannot be made in the middle of a multi-day request", ""),
    (3, "Can unpaid leave be requested for less than four weeks?", "unpaid leave of less than four weeks at any time", 0, "reworded", "+unpaid leave of less than four weeks at any time", ""),
    (3, "Can I store CUI on a personal computer?", "can never be stored on a personal machine", 0, "untouched", "+can never be stored on a personal machine", ""),
    (3, "What number do I call to confirm my new travel card?", "888-994-6722", 0, "reworded", "+888-994-6722", ""),
    (3, "When can I change benefits after a life event?", "from 30 days before the event to 60 days after the event", 0, "untouched", "+from 30 days before the event to 60 days after the event", ""),
    (3, "Does GSA IT have a Mac loaner program?", "GSA IT does not currently have a Mac Loaner Program", 0, "nearby", "+GSA IT does not currently have a Mac Loaner Program", ""),

    # ================================================================== TEST: 2023 -> 2024
    (4, "How do I sign in to my GSA email on my work phone?", "You should be prompted to sign in with your ENT username and password", 1, "rule",
     "+Only use Apple's default Mail app to access your GSA email", ""),
    (4, "Which apps can I use for two-factor authentication with Slack and GitHub?", "you can use SMS, Authy, or Google Authenticator", 1, "value",
     "+you can use SMS, or Google Authenticator", "Authy no longer approved"),
    (4, "What are the rules for my work phone's passcode?", "The new code should be known only to you", 1, "addition",
     "+It must be longer than 14 characters and contain both letters and numbers", ""),
    (4, "What is the maximum GS salary used for overtime rules?", "$176,300 in FY22", 1, "value", "+$183,500 in FY23", ""),
    (4, "What number do I call to confirm my new GSA travel card?", "888-994-6722 to confirm your account", 1, "removed", "-888-994-6722", ""),
    (4, "Which form does my supervisor sign so I can get a travel card?", "Download the Supervisory Travel Card Approval Form", 1, "removed", "-Supervisory Travel Card Approval Form", ""),
    (4, "How do I enroll in the transit subsidy?", "To receive a transit subsidy, you need to enroll using the process below", 1, "addition",
     "+Currently, the Transit Benefits system is down", ""),
    (4, "Which trainings are mandatory every year for all employees?", "- Insider Threat Awareness & Reporting", 1, "removed", "-Insider Threat Awareness & Reporting", ""),
    (4, "How long until a finished OLU course shows up in my profile?", "lag time of about four days", 1, "removed", "-lag time of about four days", ""),
    (4, "What do I do if the wrong supervisor is listed on my SF-182?", "If the default supervisor needs to be modified, please email TTS-Events@gsa.gov", 1, "rule",
     "+Select the plus icon (+) to add the additional approver", ""),
    (4, "Who has to sign my advanced sick leave paperwork?", "get signatures from your supervisor and their supervisor", 1, "rule",
     "+to your supervisors and your OHRM Workforce Relations HR Specialist", ""),
    (4, "What Tock code should 18F staff use when they are out of the office?", "- Out of Office - #670: Vacation time", 1, "addition",
     "+Extended Out of Office - #1810", "3+ weeks now uses another code"),
    (4, "Which Tock code do I use for midyear and annual performance reviews?", "GSA-mandated Non-Billable Work - #969", 1, "value",
     "+18F Administrative & Supervisory - #1814", ""),
    (4, "Who approves my travel if it is billable to a partner project?", "If your travel is billable you will need to get approval from the director of the team", 1, "rule",
     "+you will need to have the Account Manager of the project or Director of the team overseeing the project verify the budget", ""),
    (4, "What should I do if canceling a leave request causes an overlap error?", "If you run into issues after you've canceled a request, reach out to", 1, "addition",
     "+Update the Canceled request: you can change the dates, hours, and leave type", ""),
    (4, "Will IT ask for my Apple ID when they set up my phone?", "GSA IT will ask for your Apple ID and password", 1, "removed", "-GSA IT will ask for your Apple ID", ""),
    (4, "Once my supervisor approves overtime in HRLinks, is there anything else I need to do?", "Your supervisor will be notified to approve the hours", 1, "addition",
     "+you will need to manually add the hours you earned to your timesheet", ""),
    (4, "Who should I add as the recipient when I send my PSLF application in DocuSign?", "add your Workforce Relations HR Specialist as the recipient of the envelope", 1, "value",
     "+add our PSLF point of contact as the recipient of the envelope", ""),
    (4, "How many hours of annual leave can I carry over to next year?", "You can carry over a maximum of 240 annual leave hours", 0, "nearby", "+You can carry over a maximum of 240 annual leave hours", ""),
    (4, "How many hours of advanced sick leave can I request?", "You can request up to 240 hours of advanced sick leave", 0, "nearby", "+You can request up to 240 hours of advanced sick leave", ""),
    (4, "What is the most award leave I can receive in a year?", "maximum of 80 hours of award leave in a single fiscal year", 0, "untouched", "+maximum of 80 hours of award leave in a single fiscal year", ""),
    (4, "How many weeks of paid parental leave am I entitled to?", "You are entitled to 12 weeks of paid time off for the birth", 0, "untouched", "+You are entitled to 12 weeks of paid time off for the birth", ""),
    (4, "How many free counseling sessions does the EAP offer?", "You can receive six free sessions", 0, "nearby", "+You can receive six free sessions", ""),
    (4, "What topics can EAP counselors help with?", "The EAP offers sessions with licenced or credentialed counselors", 0, "reworded", "+The EAP offers sessions with licensed or credentialed counselors", "spelling fix"),
    (4, "What number can I call to be rebooked on any airline?", "(877) 472-6716_ to be rebooked on any airline", 0, "reworded", "+(877) 472-6716_ to be re-booked on any airline", ""),
    (4, "How far before departure does government contract airfare ticket?", "does not ticket until 72 hours before departure", 0, "reworded", "+does not ticket until 72 hours before departure", ""),
    (4, "When does comp time expire?", "Comp time expires one year (26 pay periods) after it is earned", 0, "nearby", "+Comp time expires one year (26 pay periods) after it is earned", ""),
    (4, "How many credit hours can I accrue at once?", "You can have up to 24 credit hours accrued", 0, "nearby", "+You can have up to 24 credit hours accrued", ""),
    (4, "Do I have to tell GSA about international travel if I hold a clearance?", "If you are travelling internationally and hold a security clearance, you are required to notify GSA", 0, "reworded",
     "+If you are traveling internationally and hold a security clearance, you are required to notify GSA", ""),
    (4, "What happens if GSA IT has no loaner laptops in stock?", "If GSA IT doesn't have any availble inventory to issue a loaner", 0, "reworded", "+If GSA IT doesn't have any available inventory to issue a loaner", ""),
    (4, "What format is a travel vendor ID number?", 'is a number in the format "E000XXXXX"', 0, "reworded", '+is a number in the format "E000XXXXX"', ""),
    (4, "How many days of leave can an organ donor take?", "up to 30 days serve as an organ donor", 0, "untouched", "+up to 30 days serve as an organ donor", ""),
    (4, "How much parental bereavement leave is there?", "two weeks (80 hours) of parental bereavement leave", 0, "untouched", "+two weeks (80 hours) of parental bereavement leave", ""),
    (4, "How much disabled veteran leave can I receive?", "you can receive up to 104 hours of disabled veteran leave", 0, "untouched", "+you can receive up to 104 hours of disabled veteran leave", ""),
    (4, "Can I use my training budget to buy books?", "ou can also use your training budget to buy books for self-guided study", 0, "reworded", "+You can also use your training budget to buy books for self-guided study", ""),
    (4, "How do I claim mileage for a personal car in Concur?", "Mileage: You must add this in as an expense", 0, "reworded", "+Mileage: You must add this in as an expense", ""),
    (4, "What absence code do I use to take religious comp time?", "select 047 - Religious Comp Used", 0, "moved", "+047 - Religious Comp Time Used", "moved to the overtime page"),
    (4, "How much paid leave can I get to vote?", "You can receive up to 4 hours for each election event", 0, "untouched", "+You can receive up to 4 hours for each election event", ""),
    (4, "How long do I have to change my health plan after a qualifying life event?", "have 60 days to enroll, modify, change, or cancel their plans", 0, "nearby", "+have 60 days to enroll, modify, change, or cancel their plans", ""),
    (4, "What do I need to document for religious observance schedule changes?", "Document your request to your supervisor, via email, in advance of the time you'll need to miss", 0, "moved",
     "+Document your request to your supervisor, via email, in advance of the time you'll need to miss", "moved to the overtime page"),
    (4, "Do I need to notify PeopleOps for a 90 day relocation?", "relocating for 120 days or less, you do not need to notify PeopleOps", 0, "nearby", "+relocating for 120 days or less, you do not need to notify PeopleOps", ""),

    # ================================================================== TEST: 2024 -> 2025
    (5, "What is the most advanced annual leave I can request?", "you cannot request more than 80 hours", 1, "rule", "-you cannot request more than 80 hours", "80 hour cap dropped"),
    (5, "If I am non-exempt, do I get paid for comp time that expires?", "If you are non-exempt: you will be paid out the hours", 1, "rule", "+When you reach the expiration date, you will forfeit the leave", ""),
    (5, "What happens to my comp time if I leave GSA?", "your comp time will follow the parameters above: either forfeited or paid out", 1, "rule", "+If you leave GSA, your comp time will be paid out", ""),
    (5, "What is the maximum GS salary for overtime purposes?", "$183,500 in FY23", 1, "value", "+$191,900 in 2024", ""),
    (5, "How do I resign from TTS?", "Send an official email to your supervisor and leavingTTS@gsa.gov", 1, "rule", "+Fill out the TTS Offboarding Form", ""),
    (5, "Where do I email approval for nonrefundable airfare?", "from your authorizing official sent to tts-travelauths@gsa.gov", 1, "value", "+from your authorizing official sent to tts-travel@gsa.gov", ""),
    (5, "Can I share my work calendar with someone outside GSA?", "You can't share calendars with anyone outside GSA", 1, "rule", "+you can share your free / busy times", ""),
    (5, "Which form do I use to change my TSP contributions?", "you'll need to fill out Form TSP-1", 1, "rule", "-Form TSP-1", ""),
    (5, "How do I move my old retirement account into the TSP?", "you'll need to fill out a Form TSP-60", 1, "rule", "+TSP offers a rollover concierge service and a self-service option", ""),
    (5, "Which email app may I use on my work iPhone?", "Only use Apple's default Mail app to access your GSA email", 1, "rule", "+You can set up email using the Gmail app or Apple's default Mail app", ""),
    (5, "What training do I need before I can get Concur access?", "Ensure you have completed the mandatory security and privacy training required of all GSA staff", 1, "addition",
     "+Please ensure you have completed this year's Travel Card Training course", ""),
    (5, "How soon will my Concur account be set up?", "Your account will be set up before the next travel office hours", 1, "value", "+Please allow 10 business days for your account setup", ""),
    (5, "Do I need the VPN to open the Vendor Request Management site?", "you'll need to be on the VPN to access this site", 1, "rule", "+You must use your GSA computer to access this site", ""),
    (5, "What organization do I enter on the CGE access request form?", 'For the purposes of Concur, use "TTS"', 1, "value", "+Q2: Director and Staff", ""),
    (5, "Is there any exception to the 12 month service requirement for paid parental leave?", "You also need to have been a federal employee for 12 months in order to access Paid Parental Leave", 1, "addition",
     "+most veterans are immediately eligible", ""),
    (5, "When should I tell PeopleOps that I am moving?", "as soon as you know your future address", 1, "rule", "+as soon as you are thinking about moving", ""),
    (5, "How do I open my profile for editing in Concur?", "In the _I want to..._ menu select Edit my profile", 1, "rule", "+dropdown menu in the top right corner and select Profile Settings", ""),
    (5, "What if I have trouble logging into Concur?", "try connecting to the GSA VPN or virtual desktop first", 1, "removed", "-try connecting to the GSA VPN or virtual desktop first", ""),
    (5, "Who do I ask before creating a private GitHub repository?", "Ask TTS Tech Portfolio before creating private repositories", 1, "value", "+Ask TTS Tech Operations before creating private repositories", ""),
    (5, "After donating leave, do I need to notify my timekeeper?", "You can ignore this message: this step is not needed", 1, "removed", "-You can ignore this message", ""),
    (5, "How do I pull a timesheet report in HR Links?", "Within the Self-Service view in HR Links, select the Employee Reports tile", 1, "removed", "-select the Employee Reports tile", ""),
    (5, "How much notice do I need to give for a leave request?", "at least three business days in advance", 0, "moved", "+at least three business days in advance", ""),
    (5, "Whose approval is needed for more than 80 hours of unpaid leave?", "To request over 80 hours of LWOP, you must get written approval from your immediate supervisor and Business Unit Director", 0, "nearby",
     "+To request over 80 hours of LWOP, you must get written approval from your immediate supervisor and Business Unit Director", ""),
    (5, "Do I have to work my final day at TTS?", "your final day at TTS must be worked in full", 0, "moved", "+your final day at TTS must be worked in full", ""),
    (5, "How many hours of advanced sick leave are available?", "You can request up to 240 hours of advanced sick leave", 0, "moved", "+You can request up to 240 hours of advanced sick leave", ""),
    (5, "What code is used for weather and safety leave?", "Administrative Leave Code 094 - Weather & Safety", 0, "moved", "+Administrative Leave Code 094", ""),
    (5, "How negative must my leave balance be to qualify for VLTP?", "anticipated negative balance of at least 24 leave hours", 0, "reworded", "+anticipated negative leave balance of at least 24 hours", ""),
    (5, "How many weeks of FMLA can I take to care for a servicemember?", "up to 26 weeks of unpaid FMLA to care for an ill servicemember", 0, "moved", "+up to 26 weeks of unpaid FMLA to care for an ill servicemember", ""),
    (5, "How long must I keep working after paid parental leave ends?", "you will return to work for at least 12 weeks after your final day on PPL", 0, "moved", "+you will return to work for at least 12 weeks after your final day on PPL", ""),
    (5, "Is the FMLA 12 month period a calendar year or rolling?", "the 12 month period is rolling", 0, "moved", "+The 12 weeks are rolling", ""),
    (5, "How long does the final SF-182 review take?", "within 2 business days of receiving the SF-182", 0, "reworded", "+within 2 business days of receiving the SF-182", ""),
    (5, "When does award leave expire?", "Award leave expires one year after it is issued", 0, "nearby", "+Award leave expires one year after it is issued", ""),
    (5, "How much sick leave do I earn each pay period?", "accrue four hours of sick leave per pay period", 0, "nearby", "+accrue four hours of sick leave per pay period", ""),
    (5, "How do I fix a work iPhone that sends mail from a strange address?", "@secure.mass360.com, tap on it to change it", 0, "reworded", "+@secure.mass360.com, tap on it to change it", ""),
    (5, "How many credit hours may I have at one time?", "You can have up to 24 credit hours accrued", 0, "nearby", "+You can have up to 24 credit hours accrued", ""),
    (5, "How much work time can I use for the Employee Assistance Program?", "allow up to 4 hours of work time to be used for pursuing EAP assistance", 0, "moved", "+use up to 4 hours of work time pursuing options from the Employee Assistance Program", ""),
    (5, "How many hours of sick leave can I use for a family funeral?", "up to 13 days (104 hours) per year of your sick leave for bereavement", 0, "moved", "+up to 13 days (104 hours) per year of your sick leave for bereavement", ""),
    (5, "How do I turn a leave request for jury duty in?", "To report Court Leave, follow the typical steps for Entering a leave request", 0, "moved", "+To report Court Leave, follow the typical steps for Entering a leave request", ""),
    (5, "How much leave can I take to donate blood?", "up to 4 hours of Administrative Leave for blood donation", 0, "nearby", "+up to 4 hours of Administrative Leave for blood donation", ""),
    (5, "What is the maximum number of military leave days I can carry over?", "You can carry over a maximum of 15 days into the next fiscal year", 0, "nearby", "+You can carry over a maximum of 15 days into the next fiscal year", ""),
    (5, "Does my FSA roll over or renew on its own?", "FSA does not automatically renew each year", 0, "untouched", "+FSA does not automatically renew each year", ""),

    # ================================================================== TEST: 2025 -> 2026
    (6, "Who do I email if I am planning a permanent move?", "email TTS-PeopleOps@gsa.gov and copy your supervisor as soon as you are thinking about moving", 1, "rule",
     "+email your supervisor as soon as you are thinking about moving", ""),
    (6, "What happens after PeopleOps gets my moving information?", "PeopleOps will provide step-by-step guidance on how to proceed", 1, "rule",
     "+your supervisor will work with TTS leadership on how to proceed", ""),
    (6, "What day are internal hiring submissions reviewed?", "Submissions are reviewed every Monday morning", 1, "value", "+Submissions are reviewed every Tuesday morning", ""),
    (6, "Which online whiteboard tool do we use with partners?", "Mural is an online collaborative whiteboard tool", 1, "rule", "+TTS will transition to FigJam", ""),
    (6, "How do I get an outside partner into our Slack as a guest?", "Request guest access through GSA IT", 1, "rule", '+submit a "Slack platform changes" ServiceNow ticket', ""),
    (6, "How do I invite people to a public Slack channel?", "send them to chat.18f.gov", 1, "removed", "-chat.18f.gov", ""),
    (6, "How do I book a room in the Chicago office?", "In Chicago, you can book rooms using BookIt", 1, "value", "+In Chicago, you can book rooms using Google calendar", ""),
    (6, "What is the dress code at the Chicago office?", "Feel free to dress how you like", 1, "rule", "+business casual is what you'll encounter most commonly", ""),
    (6, "What is the general inbox for 18F?", "General inbox: 18f@gsa.gov", 1, "value", "+General inbox: tts@gsa.gov", ""),
    (6, "Will everyone be emailed when my VLTP application is approved?", "Your supervisor will work with Outreach to send an email TTS-wide", 1, "addition", "+unless you prefer no announcement be made", ""),
    (6, "Do supervisor performance plans need a diversity measure?", 'must include the "Leveraging Diversity" measure', 1, "removed", "-Leveraging Diversity", ""),
    (6, "What does Inclusion Bot do in Slack?", "passively listens for words or phrases", 1, "removed", "-passively listens for words or phrases", "bot page deleted"),
    (6, "How do I buy back my Peace Corps service?", 'you may be eligible to "buy back" your service', 1, "addition", "+complete the form SF-3108", ""),
    (6, "Do I need to add my time off to the 18F Out of Office calendar?", "please also add an event on the Google calendar", 1, "removed", "-please also add an event on the Google calendar", ""),
    (6, "What payment method should I pick on a local voucher?", "Choose the payment method used", 1, "addition", "+The payment method for all local and miscellaneous vouchers is CASH", ""),
    (6, "How do I add our design agency to a shared Slack channel?", "Use Slack Connect to share channels with partners outside of GSA", 1, "addition", "+Request approval for Slack Connect", ""),
    (6, "Who should I tell if I find an error after my move is processed?", "You are responsible for reporting any errors to PeopleOps and GSA", 1, "value", "+You are responsible for reporting any errors to GSA HR", ""),
    (6, "How long can a temporary promotion last?", "their detail must end at 120 days", 0, "reworded", "+cannot exceed 120 days", ""),
    (6, "What Tock code covers hiring and onboarding work?", "18F Hiring / Onboarding - #1241", 0, "reworded", "+GSA-TTS Hiring / Onboarding - #1241", "organisation renamed"),
    (6, "What Tock code is for intake and scoping calls?", "18F Intake & Scoping - #1811", 0, "reworded", "+GSA-TTS Intake & Scoping - #1811", ""),
    (6, "Who approves billable travel for 18F in Concur?", "18F: 1st Line Supervisor", 0, "reworded", "+TTS: 1st Line Supervisor", ""),
    (6, "What is the EAP phone number?", "1-800-222-0364", 0, "nearby", "+1-800-222-0364", ""),
    (6, "How many hours of advanced sick leave can be approved?", "You can request up to 240 hours of advanced sick leave", 0, "untouched", "+You can request up to 240 hours of advanced sick leave", ""),
    (6, "How long do I have to use paid parental leave after a birth?", "You must use the PPL within a year of the child's birth or placement", 0, "untouched", "+You must use the PPL within a year of the child's birth or placement", ""),
    (6, "How negative must my leave balance be to receive donated leave?", "anticipated negative leave balance of at least 24 hours", 0, "nearby", "+anticipated negative leave balance of at least 24 hours", ""),
    (6, "What is the salary cap for overtime pay?", "$191,900 as of 2024", 0, "untouched", "+$191,900 as of 2024", ""),
    (6, "Is a detail at a lower GS level or the same level?", "The employee is detailed at the same GS level they currently occupy", 1, "rule", "+The employee is detailed at the same (or lower) GS level", ""),
    (6, "Can I be reimbursed for professional liability insurance?", "up to half the cost of professional liability insurance, up to $150", 0, "nearby", "+up to half the cost of professional liability insurance, up to $150", ""),
    (6, "How soon will HR tell me if my VLTP request is approved?", "within 10 business days", 0, "nearby", "+within 10 business days", ""),
    (6, "Do unused donated leave hours go back to the donor?", "All unused VLTP hours will be returned to the colleagues that donated to you", 0, "nearby", "+All unused VLTP hours will be returned to the colleagues that donated to you", ""),
    (6, "How do I vote and still get paid for the time?", "You can receive up to 4 hours for each election event", 0, "untouched", "+You can receive up to 4 hours for each election event", ""),
    (6, "How do I roll over a retirement plan into TSP?", "TSP offers a rollover concierge service", 0, "nearby", "+TSP offers a rollover concierge service", ""),
    (6, "Can I look at a candidate's social media when hiring?", "public profile almost certainly won't have anything relevant to work", 0, "reworded", "+public profile almost certainly won't have anything relevant to work", ""),
    (6, "How long is a relocation before I need to update GSA systems?", "relocating for 120 days or less, you do not need to notify PeopleOps or update GSA systems", 0, "reworded",
     "+relocating for 120 days or less, you do not need to update GSA systems", ""),
    (6, "What should I do with my Slack status when I am out?", "Update your Slack status to indicate that you are OOO", 0, "nearby", "+Update your Slack status to indicate that you are OOO", ""),

    # ================================================================== TEST: Jan 2026 -> Jun 2026
    (7, "How much paid leave can I get to vote in an election?", "You can receive up to 4 hours for each election event", 1, "rule",
     "+generally must do so on their own time", "4 paid hours became own time"),
    (7, "Can I get paid leave to volunteer as a poll worker?", "4 hours of Administrative Leave per leave year to serve as a non-partisan poll worker", 1, "rule",
     "-to serve as a non-partisan poll worker", ""),
    (7, "Can I use administrative leave to register to vote?", "You can receive Administrative Leave in order to vote, register to vote", 1, "rule", "-You can receive Administrative Leave in order to vote", ""),
    (7, "How do I get access to the TTS Figma workspace?", "you'll need to email the GSA-TTS design tool owner", 1, "rule", "+request access to your division's main folder", ""),
    (7, "How do I earn a credit hour?", "You will need to request the 1 hour in HR Links, and your supervisor will need to approve it", 1, "addition", "+time reporting code 036 (Credit Hours Earned)", ""),
    (7, "Do I need to report a personal holiday overseas if I have no clearance?", "This notification is optional if you do not hold a clearance", 1, "addition",
     "+Complete the Foreign Travel Notification Form", "new page, nothing in the cited page changed"),
    (7, "When does comp time run out?", "Comp time expires one year (26 pay periods) after it is earned", 0, "reworded", "+Comp time expires one year (26 pay periods) after it's earned", ""),
    (7, "How many credit hours can I bank?", "You can have up to 24 credit hours accrued, at any given time", 0, "reworded", "+You can have up to 24 credit hours accrued at any given time", ""),
    (7, "Do credit hours ever expire?", "they never expire", 0, "reworded", "+they never expire", ""),
    (7, "When does the 12 week return-to-work period start if I take PPL intermittently?", "after your *final* day of PPL", 0, "reworded", "+after your _final_ day of PPL", ""),
    (7, "How many weeks of unpaid leave does FMLA give me?", "up to 12 weeks of *unpaid* leave per 12 month period", 0, "reworded", "+up to 12 weeks of _unpaid_ leave per 12 month period", ""),
    (7, "Should I check for negative balances before leaving VLTP?", "leave balances are *not* negative", 0, "reworded", "+leave balances are _not_ negative", ""),
    (7, "How much of my professional liability insurance is reimbursed?", "up to half the cost of professional liability insurance, up to $150", 0, "reworded", "+up to half the cost of professional liability insurance, up to $150", ""),
    (7, "What should my separation email include?", "with reason for leaving, home address and home email", 0, "reworded", "+reason for leaving (e.g. resignation, term out, transfer, etc)", ""),
    (7, "What happens to unused travel comp time when I leave GSA?", "any unused travel comp time will be forfeited", 0, "nearby", "+any unused travel comp time will be forfeited", ""),
    (7, "What command creates an SSH signing key?", "ssh-keygen -t ed25519", 0, "reworded", "+ssh-keygen -t ed25519", ""),
    (7, "Can I share an advanced sick leave draft with HR before signing?", "we suggest drafting all 4 pieces of paperwork", 0, "reworded", "+we suggest drafting all 4 pieces of paperwork", ""),
    (7, "How long can leave balances take to move over from another agency?", "can take a *significant* amount of time to transfer to GSA", 0, "reworded", "+can take a _significant_ amount of time to transfer to GSA", ""),
    (7, "What is the maximum salary for receiving comp time?", "$191,900 in 2024", 0, "nearby", "+$191,900 in 2024", ""),
    (7, "Is travel comp time available for local travel?", "*not* local travel or commuting", 0, "reworded", "+_not_ local travel or commuting", ""),
    (7, "How much advanced sick leave could I ask for?", "You can request up to 240 hours of advanced sick leave", 0, "nearby", "+You can request up to 240 hours of advanced sick leave", ""),
    (7, "How much leave does an organ donor get?", "up to 30 days serve as an organ donor", 0, "nearby", "+up to 30 days serve as an organ donor", ""),
    (7, "Can external partners without GSA accounts be added with the Slack guest ticket?", 'submit an "Add Slack guest member" ServiceNow ticket for external partners', 0, "reworded", '+submit an "Add Slack guest member" ServiceNow ticket for external partners', ""),
    (7, "What day are internal hiring requests reviewed?", "Submissions are reviewed every Tuesday morning", 0, "untouched", "+Submissions are reviewed every Tuesday morning", ""),
]


def main():
    corpus = json.load(gzip.open(ROOT / "data" / "handbook.json.gz"))
    rel, blobs = corpus["releases"], corpus["blobs"]
    text = ["\n".join(blobs[h] for h in r["files"].values()) for r in rel]
    norm = lambda s: re.sub(r"\s+", " ", s)
    rows, bad, seen = [], 0, set()
    for n, (step, q, quote, label, kind, check, note) in enumerate(CASES):
        errs = []
        docs = [p for p, h in rel[step]["files"].items() if norm(quote) in norm(blobs[h])]
        if not docs:
            errs.append(f"old quote missing: {quote!r}")
        present = norm(check[1:]) in norm(text[step + 1])
        if present != (check[0] == "+"):
            errs.append(f"check failed: {check!r}")
        if (step, q) in seen:
            errs.append("duplicate")
        seen.add((step, q))
        if (label == 1) != (kind in ("value", "rule", "removed", "addition")):
            errs.append("label/kind mismatch")
        for e in errs:
            bad += 1
            print(f"[{step}] {q} :: {e}")
        rows.append({"id": f"s{step}-{n:03d}", "split": "dev" if step < 4 else "test", "step": step,
                     "from": rel[step]["date"], "to": rel[step + 1]["date"], "question": q, "old_quote": quote,
                     "gold_docs": docs, "needs_recall": label, "kind": kind, "check": check, "note": note})
    if bad:
        sys.exit(f"{bad} problems")
    (ROOT / "benchmark" / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    from collections import Counter
    print(len(rows), Counter((r["split"], r["needs_recall"]) for r in rows))
    print(Counter((r["split"], r["kind"]) for r in rows))


if __name__ == "__main__":
    main()
