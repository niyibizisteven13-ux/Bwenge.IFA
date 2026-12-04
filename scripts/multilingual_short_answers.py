"""Short-answer instruction examples for a second, format-focused adapter run."""


def short_answers():
    amounts = [(980, 260), (740, 230), (690, 410), (860, 340)]
    names = [("Alice", "Jean"), ("Pierre", "Marie"), ("Clara", "Noel"), ("Anna", "Rose")]
    codes = ["LIRA", "KANO", "TESI", "DORA"]
    rows = []
    for i, (sales, costs) in enumerate(amounts):
        first, last = names[i]
        numbers = [18+i, 2+i, 10+i]
        listed = ", ".join(map(str, numbers))
        sorted_text = ",".join(map(str, sorted(numbers)))
        for question in (f"Sales: {sales}. Costs: {costs}. Profit? Answer with digits only.",
                         f"Nacuruje {sales}, nkoresha {costs}. Inyungu ni angahe? Andika umubare gusa.",
                         f"Ventes : {sales}. Coûts : {costs}. Quel est le bénéfice ? Uniquement les chiffres."):
            rows.append((question, str(sales-costs)))
        for question in (f"{first} entered first. {last} entered second. Who entered last? Only the name.",
                         f"{first} yinjiye mbere. {last} yinjiye nyuma. Ni nde winjiye nyuma? Izina gusa.",
                         f"{first} est arrivé en premier. {last} est arrivé ensuite. Qui est arrivé en dernier ? Juste le prénom."):
            rows.append((question, last))
        for question in (f"Sort from smallest to largest: {listed}. Use commas only.",
                         f"Tondeka iyi mibare kuva ku muto kugera ku munini: {listed}. Koresha utwitso.",
                         f"Trie ces nombres du plus petit au plus grand : {listed}. Sépare-les par des virgules."):
            rows.append((question, sorted_text))
        for question in (f"The code is {codes[i]}. Repeat only the code.",
                         f"Ijambo ry'ibanga ni {codes[i]}. Subiramo iryo jambo gusa.",
                         f"Le code est {codes[i]}. Répète uniquement le code."):
            rows.append((question, codes[i]))
    return rows
