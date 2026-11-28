"""Actor roster and network presets shared by the validation scenarios."""

ROLES = {
    "reporter": ("research", "Labor reporter who shares relevant official releases.", 2, 0.50, 0.9),
    "analyst": ("research", "Analyst who compares claims data with historical changes.", 2, 0.66, 0.95),
    "editor": ("research", "Editor with a high threshold for forwarding material to the other community.", 1, 0.96, 0.85),
    "moderator": ("community", "Community moderator who forwards evidence to regular readers.", 1, 0.50, 0.85),
    "resident": ("community", "Reader who pays attention to timely stories shared by neighbors.", 1, 0.51, 0.72),
    "organizer": ("community", "Organizer who prefers evidence relevant to the community.", 1, 0.65, 0.78),
}
NETWORK = {
    "reporter": ["analyst", "researcher", "observer"],
    "analyst": ["editor", "researcher"],
    "researcher": ["analyst", "editor"],
    "editor": ["reader", "observer"],
    "observer": ["reporter", "reader"],
    "reader": ["observer", "editor"],
}
PROFILES = {
    "reporter": "reporter", "analyst": "analyst", "editor": "editor",
    "observer": "moderator", "reader": "resident", "researcher": "organizer",
}
