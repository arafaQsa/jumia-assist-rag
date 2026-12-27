def retrieval_hit(results, expected_source_titles):
    expected = {title.strip().lower() for title in expected_source_titles if title.strip()}
    returned = {item["source_title"].strip().lower() for item in results}
    return bool(expected & returned)


def hit_rate(rows):
    if not rows:
        return None
    return sum(1 for row in rows if row) / len(rows)
