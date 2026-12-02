# Lab 2 - Activity Outcomes (Group 4: Sipwise)

**Challenge (Group 4 - The Dehydrated Student):** students can spend hours in lectures, labs and study sessions without drinking water and only drink when they feel thirsty. The task was to design a product that helps students keep a better drinking habit, using an LLM as a product-development partner.

Group pitch: [`Sipwise___Group_4_Pitch.pdf`](Sipwise___Group_4_Pitch.pdf) (13 slides). Mockup: "Sipwise - Hydration Mockup" in Figma (link in the last slides).

## Product concept
**Sipwise** - "Drink water on your class schedule, not when you're already thirsty." An app and a smart bottle cap that work together and time reminders around the student's timetable.

## Problem
- Back-to-back lectures, labs and study sessions keep the bottle in the bag.
- Students notice thirst too late.
- Fixed hourly reminders buzz during class, so people switch them off.

## Target user
University students with packed timetables who carry a bottle but forget to drink from it (long lecture blocks, lab sessions, exam season and long study nights).

## Key features
- **Nudges at class breaks:** timed from the timetable, never in the middle of a lecture.
- **ESP32 smart cap:** counts each sip, glows amber when the student falls behind and blue after a sip.
- **Left-behind alert:** Bluetooth proximity warns when the bottle is not with the student.
- **AI timetable import:** upload a photo or PDF of the timetable and the sip plan is built from it.
- **AI-written notifications:** each message mentions the next class or a friend's streak.
- **Manual logging:** for drinks from a cup (for example "had a Milo at the canteen").
- **Friends' streaks** and a **campus refill map** (nearest water point and distance).

## How the LLM is used in the product
1. Reads a photo or PDF of the timetable and finds the classes and break times.
2. Takes changes in plain words (for example "my Thursday lab moved to 3pm") and updates the plan.
3. Writes the notifications, and estimates the amount for a manual entry.

## How a nudge is decided
Timetable + sip count from the cap + today's heat decide whether the student is behind target. In a lecture the cap only glows amber, and the AI-written nudge is sent at the next break.

## Hardware
Open sensor counts sips, ESP32 (Bluetooth and Wi-Fi) sends the count to the phone over Bluetooth LE, LED ring, rechargeable battery, and Wi-Fi only as a backup sync.

## Deliverables
Product concept, name, key features, target user, visual prototype/mock-up (Figma), and a 2-3 minute final presentation (the pitch above).