"""Small AIRPORT_LIST stub for outlines/vLLM guided-decoding imports.

The Llama evaluation pipeline does not use airport-code guided decoding, but
vLLM imports outlines' optional type modules at startup. The PyPI
``pyairports==0.0.1`` package currently does not provide ``pyairports.airports``,
so this local compatibility module keeps evaluation startup deterministic.
"""

AIRPORT_LIST = [
    ("United States", "New York", "John F. Kennedy International Airport", "JFK"),
    ("United States", "Los Angeles", "Los Angeles International Airport", "LAX"),
    ("United Kingdom", "London", "Heathrow Airport", "LHR"),
]
