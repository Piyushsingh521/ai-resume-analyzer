"""Build a daily study schedule around the candidate's evidence and gaps."""
import math

PRACTICE = {
    "concurrency": ("thread pools, locks and race conditions",
                    "Implement a bounded producer-consumer queue and stress-test concurrent access",
                    "Diagnose a race condition and compare locking with message passing"),
    "microservices": ("REST versus gRPC, timeout budgets and circuit-breaker patterns",
                      "Design a two-service checkout flow and simulate a downstream timeout",
                      "Explain how retries and circuit breakers affect latency and availability"),
    "data structures": ("arrays, hash maps, heaps and trees", "LeetCode Two Sum and Top K Frequent Elements",
                        "Choose a structure for a top-k stream and explain its time and space costs"),
    "algorithms": ("binary search, BFS and DFS", "LeetCode Binary Search and Number of Islands",
                   "Compare BFS and DFS for shortest paths and walk through an edge case"),
    "distributed systems": ("partitioning, replication, timeouts and retries",
                            "Sketch a URL shortener and decide where to shard, cache and retry",
                            "Design a rate limiter and explain behavior when a node fails"),
    "docker": ("images, layers, volumes and networking", "Containerize a small API and test its health endpoint",
               "Debug a container that starts but cannot reach its database"),
    "sql": ("joins, grouping, indexes and query plans", "Write a top-N-per-group query and inspect its plan",
            "Explain how you would diagnose a slow join"),
}


def practice_for(topic):
    if topic.casefold() in PRACTICE:
        return PRACTICE[topic.casefold()]
    return (f"{topic} fundamentals, failure modes and testing",
            f"Build a small {topic} example with one normal test and one edge-case test",
            f"Explain a concrete {topic} design choice, one alternative, and how you measured the result")


class InterviewPrepPlanner:
    def generate_plan(self, parsed_resume, jd_analysis, gap_analysis, days=7, hours_per_day=2):
        if isinstance(days, bool) or not isinstance(days, int) or days < 1:
            raise ValueError("Preparation days must be a positive integer.")
        if (isinstance(hours_per_day, bool) or not isinstance(hours_per_day, (int, float))
                or not math.isfinite(hours_per_day) or not 0 < hours_per_day <= 24):
            raise ValueError("Daily study hours must be greater than zero and at most 24.")
        topics = gap_analysis["missing_skills"] + gap_analysis["matched_skills"]
        if not topics:
            topics = ["the role's core responsibilities"]
        section = gap_analysis["missing_sections"]
        exp_status = gap_analysis["experience_gaps"]["status"]
        evidence_task = ("Draft truthful examples for " + ", ".join(section) if section
                         else "Prepare a concise resume walkthrough using accomplishments you can verify.")
        if exp_status in {"unverified", "below"}:
            evidence_task += " Review role dates and prepare an honest explanation of your relevant experience."
        phase_dates = (
            ("Foundation", max(1, int(days * 0.4))),
            ("Practice", max(2, int(days * 0.8))),
            ("Sharpening", days),
        )
        tasks = {
            "Foundation": lambda topic: [f"Review {practice_for(topic)[0]}. Write a one-page explanation.", evidence_task],
            "Practice": lambda topic: [practice_for(topic)[1] + ". Record complexity, tests, and one mistake.",
                                       "Rehearse one STAR answer aloud."],
            "Sharpening": lambda topic: [f"Timed mock prompt: {practice_for(topic)[2]}.",
                                         "Review mistakes and rehearse the opening pitch."],
        }
        schedule = []
        for day in range(1, days + 1):
            topic = topics[(day - 1) % len(topics)]
            if days == 1:
                phases = list(tasks)
            elif days == 2:
                phases = ["Foundation", "Practice"] if day == 1 else ["Sharpening"]
            else:
                phases = [next(name for name, end in phase_dates if day <= end)]
            activities = [{"phase": phase, "tasks": tasks[phase](topic),
                           "hours": hours_per_day / len(phases)} for phase in phases]
            schedule.append(dict(day=day, phase=" + ".join(phases), hours=hours_per_day,
                                 topic=topic, activities=activities))
        milestones = [dict(day=row["day"], goal=f"Complete {row['phase'].lower()} activities.")
                      for index, row in enumerate(schedule)
                      if index + 1 == days or schedule[index + 1]["phase"] != row["phase"]]
        return dict(total_days=days, hours_per_day=hours_per_day,
                    total_hours=days * hours_per_day, schedule=schedule, milestones=milestones)
