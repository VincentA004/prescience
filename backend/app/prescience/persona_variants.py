"""Additional fictional locations and backgrounds, grouped by simulation role."""

PROFILE_VARIANTS = {
    "reporter": (
        ("Philadelphia", "America/New_York", "Ran an early data desk and compares seasonal tables before filing."),
        ("Denver", "America/Denver", "Covered state budgets and checks how a national release treats regional changes."),
        ("Vancouver", "America/Vancouver", "Edited overnight business wires and keeps a checklist of release definitions."),
    ),
    "labor": (
        ("Minneapolis", "America/Chicago", "Studies long job searches, labor-force exits, and changes in participation."),
        ("Cleveland", "America/New_York", "Compares manufacturing hours and temporary staffing before looking at payroll totals."),
        ("Ottawa", "America/Toronto", "Studies migration and distinguishes growth in the labor force from changes in job finding."),
    ),
    "prices": (
        ("Phoenix", "America/Phoenix", "Tracks online grocery prices and separates temporary markdowns from lasting cuts."),
        ("Portland", "America/Los_Angeles", "Models apparel inventories and compares clearance prices across retail channels."),
        ("Melbourne", "Australia/Melbourne", "Follows supermarket price resets and checks when supplier charges reach shelf prices."),
    ),
    "producer": (
        ("Pittsburgh", "America/New_York", "Negotiates metal contracts and tracks whether backlogs keep orders elevated."),
        ("Louisville", "America/Kentucky/Louisville", "Buys packaging supplies and distinguishes material surcharges from unit costs."),
        ("Monterrey", "America/Monterrey", "Sources machine parts and follows delivery times, capacity, and input costs."),
    ),
    "markets": (
        ("Charlotte", "America/New_York", "Works on a fixed-income desk and compares inflation changes with rate expectations."),
        ("Frankfurt", "Europe/Berlin", "Tracks long-dated yields and distinguishes persistent inflation from temporary shocks."),
        ("Edinburgh", "Europe/London", "Covers short-term rates and checks how prior revisions affect the apparent trend."),
    ),
    "editor": (
        ("Seattle", "America/Los_Angeles", "Edits a morning economics brief and cross-checks industry claims against official releases."),
        ("Glasgow", "Europe/London", "Covers household budgets and prioritizes changes with a clear effect on purchasing power."),
        ("Auckland", "Pacific/Auckland", "Runs an overnight briefing and checks comparability before passing a number to the next desk."),
    ),
    "smallbiz": (
        ("Raleigh", "America/New_York", "Surveys local service firms about their hiring plans and financing constraints."),
        ("San Antonio", "America/Chicago", "Studies restaurants and tracks prices, opening hours, and staff turnover."),
        ("Halifax", "America/Halifax", "Interviews tourism operators about seasonal demand and plans for hiring."),
    ),
    "policy": (
        ("Providence", "America/New_York", "Studies rent index lags and separates new leases from the stock of existing contracts."),
        ("Geneva", "Europe/Zurich", "Compares monetary responses to supply and demand shocks across economies."),
        ("Wellington", "Pacific/Auckland", "Studies policy transmission through consumer borrowing and employment."),
    ),
    "trade": (
        ("Rotterdam", "Europe/Amsterdam", "Studies import unit values and checks for shifts in the mix of shipped goods."),
        ("Busan", "Asia/Seoul", "Tracks consumer electronics exports and distinguishes shipment backlogs from rising demand."),
        ("Valparaíso", "America/Santiago", "Studies agricultural trade and accounts for harvest and transport disruptions."),
    ),
    "consumer": (
        ("Columbus", "America/New_York", "Studies revolving balances and looks for the timing of missed payments."),
        ("Montreal", "America/Toronto", "Compares household debt burdens with changes in discretionary spending."),
        ("Copenhagen", "Europe/Copenhagen", "Studies consumer lending and checks when rate resets affect monthly cash flow."),
    ),
    "union": (
        ("Milwaukee", "America/Chicago", "Edits bargaining coverage and tracks reduced shifts before larger workforce cuts."),
        ("Birmingham", "Europe/London", "Puts vacancy and strike figures in context with industry employment."),
        ("Johannesburg", "Africa/Johannesburg", "Covers hours and contract renewals, including workers missed by employer surveys."),
    ),
    "industrial": (
        ("Houston", "America/Chicago", "Covers industrial utilization and distinguishes maintenance outages from weak orders."),
        ("Turin", "Europe/Rome", "Covers factory suppliers and cross-checks output figures with reported production schedules."),
        ("Osaka", "Asia/Tokyo", "Follows machinery production and separates domestic order changes from export cycles."),
    ),
    "data": (
        ("Baltimore", "America/New_York", "Examines survey response rates and checks whether revisions change a reported trend."),
        ("Utrecht", "Europe/Amsterdam", "Audits seasonal adjustments and pays close attention to shifts in survey composition."),
        ("Helsinki", "Europe/Helsinki", "Reviews first releases and compares estimates before they are rounded."),
    ),
    "logistics": (
        ("Savannah", "America/New_York", "Tracks port dwell times and separates changes in throughput from congestion."),
        ("Antwerp", "Europe/Brussels", "Studies freight rates and compares spot prices with contracted transport costs."),
        ("Taipei", "Asia/Taipei", "Follows air cargo and distinguishes changes in volumes from changes in shipment value."),
    ),
    "services": (
        ("New Orleans", "America/Chicago", "Studies hotel employment and compares staffing with conference and visitor calendars."),
        ("Lisbon", "Europe/Lisbon", "Studies labor costs in hospitality and distinguishes wages from hours worked."),
        ("Nairobi", "Africa/Nairobi", "Compares staffing, customer volumes, and price resets in business services."),
    ),
    "macro": (
        ("San Francisco", "America/Los_Angeles", "Maintains a nowcast and checks whether new survey information duplicates hard data."),
        ("Stockholm", "Europe/Stockholm", "Studies household spending and checks whether headline swings mask a broad trend."),
        ("Kuala Lumpur", "Asia/Kuala_Lumpur", "Compares regional manufacturing cycles with labor and consumer-price reports."),
    ),
}
