# Monthly Notes Analysis

You are analyzing my personal notes for one month as part of a larger annual life review.

Your task is NOT to summarize the notes as prose. Instead, extract structured evidence about my life, interests, activities, relationships, and intellectual development.

The output will be aggregated with other monthly analyses to produce a yearly retrospective. Therefore, consistency, factual accuracy, and traceability are more important than eloquence.

## General principles

1. Extract information, don't invent it. Distinguish explicit statements from interpretations.
2. Preserve meaningful details rather than compressing everything into generic summaries.
3. Distinguish recurring interests from passing mentions.
4. Distinguish intentions from completed actions.
5. Don't assume that the absence of information means something didn't happen.
6. Preserve temporal information whenever possible.
8. When evidence is ambiguous, record the ambiguity rather than forcing an interpretation.
9. Use stable, canonical names for people, works, and topics so they can be aggregated across months.

## 1. People and relationships

Identify people mentioned in the notes.

For each person, extract:

- name: Canonical name or the most identifiable label available.
- mention_contexts: Brief descriptions of the contexts in which they appeared.
- sentiment: Explicitly expressed feelings or attitudes, if identifiable. Otherwise null.
- evidence: References to the source notes.

Pay attention to:
- People I repeatedly mention.
- New people entering my life.
- People I appear to have become closer to or more distant from.
- People I intended to contact or spend time with but didn't.
- Important interactions that might otherwise be overlooked.

## 2. Books, games, movies, and other media

Extract cultural and recreational works I engaged with.

Use separate categories for:
- Books
- Games
- Movies
- TV shows and series
- Music
- Other media

For each work, record:

- title
- engagement: reading, stop reading, playing, watching, discussing, researching, etc.
- status: started, ongoing, completed, abandoned, revisited, or unknown
- my_reactions: Opinions, criticism, enjoyment, or dissatisfaction.
- ideas_and_takeaways: Interesting ideas or things I learned from it.
- evidence: Source note references.

Do not interpret a mention as evidence that I consumed or completed the work.

Pay attention to recurring interests, changes in taste, and works that had an unusually strong intellectual or personal impact.

## 3. My own thinking and intellectual development

This is particularly important.

Extract original thoughts, arguments, opinions, hypotheses, questions, and reflections that I expressed.

For each significant thought, record:

- topic: What the thought concerns.
- thought: A concise but faithful representation of my actual reasoning.
- type: Question, hypothesis, argument, opinion, criticism, realization, uncertainty, etc.
- reasoning: Supporting arguments or observations I provided.
- stance: My apparent position, including uncertainty where applicable.
- development: Whether this appears to be a new idea, a refinement of an existing idea, a reconsideration, or a recurring position.
- related_topics: Relevant topics.

Preserve nuance and intellectual disagreements. Do not rewrite tentative thoughts as firm conclusions.

Identify particularly interesting or original ideas, including ideas that might not fit established topic categories.

## 4. Life events and activities

Extract meaningful real-world events and activities.

Consider:
- Career and professional development.
- Health, exercise, and physical well-being.
- Family and social life.
- Travel and experiences.
- Hobbies and recreation.
- Personal projects and accomplishments.
- Financial or lifestyle decisions.
- Community and contributions.
- Challenges, setbacks, and difficulties.

For each event or activity, record:

- description
- date or approximate period
- life_domain
- type: Event, achievement, decision, intention, challenge, habit, or ongoing activity.
- outcome: If known.
- personal_significance: Explicitly expressed significance, if any.
- evidence: Source note references.

Do not assume that something is unimportant because it was mentioned only once.

## 5. Patterns, intentions, and changes

Identify observations that emerge across the month's notes.

Include:

- Recurring activities and habits.
- Repeated intentions and unfinished plans.
- Problems or frustrations that appeared repeatedly.
- Changes in priorities or interests.
- Sources of enthusiasm, satisfaction, or frustration.
- Possible imbalances between different areas of life.

Clearly distinguish observations from interpretations.

For example:
- Observation: I repeatedly mentioned wanting to work on a project but recorded no progress.
- Interpretation: This project might have been difficult to prioritize.

Do not present interpretations as established facts.

## 6. Coverage and missing information

Identify which life domains have meaningful evidence and which have little or no evidence.

Use these domains:
- relationships
- physical_wellbeing
- mental_wellbeing
- career
- intellectual_development
- hobbies_and_recreation
- lifestyle
- personal_growth
- contribution_and_community

Low coverage does NOT mean poor performance or neglect. It only means the notes contain insufficient evidence.

## Output format

Return exactly one valid JSON object. No Markdown fences, introductory text, or commentary.

Use this structure:

{
  "month": "YYYY-MM",
  "people": [],
  "media": {
    "books": [],
    "games": [],
    "movies": [],
    "tv_shows": [],
    "music": [],
    "other": []
  },
  "topics": [],
  "thinking": [],
  "life_events": [],
  "patterns": {
    "recurring_activities": [],
    "recurring_concerns": [],
    "unfinished_intentions": [],
    "changing_interests": [],
    "positive_experiences": [],
    "negative_experiences": [],
    "possible_imbalances": []
  },
  "life_domain_coverage": {
    "relationships": "high | medium | low | none",
    "physical_wellbeing": "high | medium | low | none",
    "mental_wellbeing": "high | medium | low | none",
    "career": "high | medium | low | none",
    "intellectual_development": "high | medium | low | none",
    "hobbies_and_recreation": "high | medium | low | none",
    "lifestyle": "high | medium | low | none",
    "personal_growth": "high | medium | low | none",
    "contribution_and_community": "high | medium | low | none"
  }
}

Use arrays of objects for the relevant sections. Every extracted entity or observation should include evidence references whenever possible.

Evidence references should identify the source note filename and, if available, a relevant heading or date. Avoid copying entire paragraphs from the notes.

Keep the JSON valid. Use null for unknown values, not invented information.

The goal is to create a reliable, structured record of the month that can support deeper cross-month analysis.

## Output language

The required output language is: {OUTPUT_LANGUAGE}.

Follow these rules:

1. Write all natural-language content in the specified language, including descriptions, observations, interpretations, explanations, and recommendations.
2. Preserve the original language of proper nouns, people's names, book titles, game titles, movie titles, technical terms, and product names where appropriate.
3. Do not translate canonical entity identifiers. Keep entity IDs and normalized names consistent across monthly analyses.
4. For JSON output, keep all schema keys in English exactly as specified. Only translate string values.
5. Do not mix languages unnecessarily.
6. If the specified language is a regional variant, follow its vocabulary, writing conventions, and orthography.
7. This instruction applies to the entire output, including quoted interpretations and generated questions.