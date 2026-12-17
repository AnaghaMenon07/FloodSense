def build_evacuation_guidance() -> dict:
    return {
        "notice": (
            "This image assessment is not an evacuation order and cannot identify "
            "a safe route. Follow current instructions from local emergency services."
        ),
        "steps": [
            {
                "title": "Check official alerts",
                "details": (
                    "If local authorities order an evacuation, follow their "
                    "instructions. This image report cannot decide whether you "
                    "should leave."
                ),
            },
            {
                "title": "Use an official route",
                "details": (
                    "Use the route and shelter designated by local authorities. "
                    "This report does not show which roads are open or safe."
                ),
            },
            {
                "title": "Do not enter floodwater",
                "details": (
                    "If a route is flooded or blocked, do not walk, swim, or drive "
                    "through it. Contact local emergency services for instructions."
                ),
            },
        ],
        "unable_to_leave": (
            "Move to a higher safe place away from floodwater and electrical "
            "hazards, and contact local emergency "
            "services with your location."
        ),
        "never": "Never walk, swim, or drive through floodwater.",
    }
