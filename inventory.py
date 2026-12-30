"""Original intent and inventory descriptions used to train and audit search."""
import re


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


TOPICS = {
    "rain-shell": ("waterproof jacket storm shell taped seams",
                   "stay dry in the rain|need a waterproof coat|coat for wet weather",
                   "coat to stay dry|wet weather rain coat"),
    "camp-stove": ("backpacking stove flame burner fuel canister",
                    "portable cooker for meals|prepare hot food outside|need a camping burner",
                    "outside cooker for hot meals|prepare food with portable burner"),
    "bike-lamp": ("rechargeable bicycle lamp handlebar beam",
                  "see while cycling at night|need bike illumination|light for dark rides",
                  "cycling light for dark rides|night bike illumination"),
    "sleep-pad": ("insulated sleeping pad inflatable ground mat",
                  "padding under my bedroll|need a warm ground cushion|air mat for sleeping",
                  "warm cushion under bedroll|padding for ground sleeping"),
    "water-filter": ("backcountry water filter hollow fiber purifier",
                     "make creek water drinkable|need clean drinking water|remove sediment from stream water",
                     "drinkable stream water|remove sediment for clean drinking water"),
    "climbing-shoe": ("rubber rock climbing shoe aggressive toe edging",
                      "footwear for steep walls|need grip on small holds|shoes for indoor bouldering",
                      "grip for indoor holds|footwear for steep bouldering"),
    "snow-gaiter": ("snow gaiter boot cuff calf winter waterproof",
                   "keep slush out of boots|cover my lower leg|need a barrier over footwear",
                   "slush barrier over boots|lower leg cover for footwear"),
    "field-binoculars": ("compact binoculars optics magnification birds lenses",
                         "watch distant wildlife|see far away animals|need optics for bird watching",
                         "watch far away wildlife|see distant birds"),
}


def build_fixture():
    documents = {}
    train_queries = []
    test_queries = []
    for topic, (description, train, test) in TOPICS.items():
        parts = description.split()
        for number in range(48):
            keywords = " ".join(parts[number % len(parts):] + parts[:number % len(parts)])
            style = ("trail edition", "compact gear", "weekend pack", "field series")[number % 4]
            documents[f"{topic}/{number:02}"] = f"{style} item {number:02}: {keywords}"
        train_queries.extend((topic, text) for text in train.split("|"))
        test_queries.extend((topic, text) for text in test.split("|"))
    return documents, train_queries, test_queries
