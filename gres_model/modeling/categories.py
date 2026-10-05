SUPERCLASS_NAMES = (
    "person",
    "animal",
    "vehicle",
    "food",
    "kitchen",
    "furniture",
    "indoor",
    "appliance",
    "electronic",
    "outdoor",
    "accessory",
    "sports",
)

SUPERCLASS_CATEGORY_IDS = (
    (1,),
    (16, 17, 18, 19, 20, 21, 22, 23, 24, 25),
    (2, 3, 4, 5, 6, 7, 8, 9),
    (52, 53, 54, 55, 56, 57, 58, 59, 60, 61),
    (44, 46, 47, 48, 49, 50, 51),
    (62, 63, 64, 65, 67, 70),
    (84, 85, 86, 87, 88, 89, 90),
    (78, 79, 80, 81, 82),
    (72, 73, 74, 75, 76, 77),
    (10, 11, 13, 14, 15),
    (27, 28, 31, 32, 33),
    (34, 35, 36, 37, 38, 39, 40, 41, 42, 43),
)

COCO_TO_SUPERCLASS = {
    category_id: superclass_id
    for superclass_id, category_ids in enumerate(SUPERCLASS_CATEGORY_IDS)
    for category_id in category_ids
}
