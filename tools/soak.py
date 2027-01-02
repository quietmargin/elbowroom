#!/usr/bin/env python3
"""A long conversation to see whether decode speed holds as the context and the session grow.
Every turn asks for a new text of about 700 tokens, so the context grows by about 750 tokens a turn.

Usage:
  soak.py conv <out.conv> [turns]            the conversation as a file for `elbowroom converse`
  soak.py drive <port> <out.json> [turns]    the same turns against a running llama-server, one line per request
  soak.py table <log of converse or of drive>...   tokens/s by context, one column per log
  soak.py grew <log of converse or of drive>       fails if the context did not grow with the replies"""
import json
import re
import sys
import urllib.request

# 15 kinds of request with 10 subjects each: 150 turns of which no two are alike, so the replies do not repeat either
KINDS = [
    ('Write a Python module that implements {}, with docstrings and a small usage example.', [
        'an interval tree', 'a CSV parser that handles quoted fields', 'a token bucket rate limiter', 'a priority queue with changeable priorities', 'a text diff by longest common subsequence',
        'a Markdown table formatter', 'an LRU cache with expiry times', 'a topological sort that reports cycles', 'a roman numeral converter both ways', 'a k-d tree for nearest neighbours']),
    ('Explain in about 500 words of plain prose {}.', [
        'how a sundial is laid out for a given latitude', 'why bread goes stale', 'how a suspension bridge carries its load', 'what makes a violin string sound its note', 'how vaccines train the immune system',
        'why the sea is salty', 'how a mechanical watch keeps time', 'what causes the seasons on Mars', 'how glaciers carve valleys', 'why some metals rust and others do not']),
    ('Write a dialogue of about 500 words between {}.', [
        'a retired sea captain and a customs clerk', 'two chess players after a lost final', 'a landlord and a beekeeper', 'a surgeon and her former teacher', 'a ghost and an estate agent',
        'two astronauts who disagree about a repair', 'a translator and a stubborn poet', 'a grandfather and a drone pilot', 'a judge and a street musician', 'a shepherd and a surveyor']),
    ('Write a program in Rust that {}, with error handling and comments.', [
        'counts word frequencies in a file', 'draws a Mandelbrot set as ASCII', 'solves a Sudoku by backtracking', 'watches a folder for changed files by polling', 'encodes and decodes Base64',
        'plays the game of life in a terminal', 'merges sorted number files', 'evaluates arithmetic expressions with brackets', 'prints a calendar for a month', 'packs files into a simple archive']),
    ('Plan {} step by step, with the numbers you assume and the arithmetic shown.', [
        'a walking holiday of nine days along a coast', 'the heating of a greenhouse of 60 square metres', 'a wedding meal for 85 guests', 'the move of a library of 40,000 books', 'a solar installation for a farm',
        'a marathon training of sixteen weeks', 'the painting of a church tower', 'a school trip for 52 pupils to a mine', 'a vegetable garden that feeds four people', 'the crossing of a desert with six camels']),
    ('Tell the history of {} in about 500 words, in order of time.', [
        'the pencil', 'the Hanseatic League', 'coffee in Europe', 'the metric system', 'paper making',
        'the bicycle', 'the Silk Road', 'printing with movable type', 'the potato', 'the lighthouse']),
    ('Write SQL for {}: the tables, some rows of example data, and five useful queries with a sentence on each.', [
        'a veterinary practice', 'a chess league', 'an airport baggage system', 'a wine merchant', 'a blood donation service',
        'a theatre with seat bookings', 'a parts store for tractors', 'a genealogical archive', 'a ski rental shop', 'a bus timetable']),
    ('Write a short story of about 500 words that begins with this sentence: {}', [
        '"The map had been drawn by someone who had never left the island."', '"Nobody had wound the clock since Tuesday."', '"My aunt kept a crocodile, though only on paper."', '"The last tram was already full of snow."', '"It was the third time that the bridge had asked for my name."',
        '"The orchard belonged to two brothers who did not speak."', '"On the day the radio came, the dog disappeared."', '"She sold umbrellas in a town without rain."', '"The lift stopped between the ninth floor and something else."', '"We found the piano in the river."']),
    ('Compare {} in detail: where each is better, where each fails, and what you would choose for what.', [
        'B-trees and LSM trees', 'timber frames and brick walls', 'sailing boats with one mast and with two', 'TCP and QUIC', 'oil paint and watercolour',
        'nuclear and hydroelectric power', 'monorepos and many small repositories', 'the harpsichord and the piano', 'heat pumps and gas boilers', 'Bayesian and frequentist statistics']),
    ('Prove or derive {} and explain every step for a student in the first year.', [
        'that the square root of 2 is irrational', 'the quadratic formula', 'that there are infinitely many primes', 'the sum of the first n cubes', 'the formula for the volume of a cone',
        'that the harmonic series diverges', 'the law of cosines', 'Bayes\' theorem', 'the derivative of the sine', 'that a tree with n nodes has n - 1 edges']),
    ('Write a detailed recipe for {}, with quantities, times and the mistakes to avoid.', [
        'a sourdough rye loaf', 'a fish soup from Marseille', 'pickled cucumbers', 'a layered honey cake', 'a vegetable curry with coconut',
        'ravioli with pumpkin', 'a smoked aubergine dip', 'a cherry strudel', 'black bean stew', 'a clear chicken broth']),
    ('Write a shell script with comments that {}, and then explain its weak points.', [
        'rotates log files by size', 'makes incremental backups with rsync', 'finds duplicate files by checksum', 'reports disks that are nearly full', 'renames photos by their date',
        'checks a list of web addresses', 'restarts a service that hangs', 'splits a large video into parts', 'compares two folders', 'cleans old branches from a git repository']),
    ('Answer in German, in about 400 words: {}', [
        'Wie entsteht ein Gewitter?', 'Warum fliegen Zugvögel in Formation?', 'Was macht ein Notar?', 'Wie wird Käse gereift?', 'Wozu dient ein Schiffshebewerk?',
        'Wie funktioniert ein Kühlschrank?', 'Was war die Hanse für die Städte im Norden?', 'Wie lernt ein Kind zwei Sprachen?', 'Warum ist der Himmel abends rot?', 'Wie baut man eine Trockenmauer?']),
    ('Write a letter of about 400 words: {}.', [
        'a tenant complains about a leaking roof', 'a botanist asks a monastery for old seeds', 'a mayor thanks the fire brigade', 'an inventor offers a folding ladder to a museum', 'a sailor writes home from Valparaiso',
        'a teacher recommends a difficult pupil', 'a baker answers a bad review', 'a scientist withdraws a paper', 'a widow gives away a telescope', 'a football club asks for a new pitch']),
    ('Design {}: the parts, how they talk to each other, what can go wrong, and how you would test it.', [
        'a traffic light controller for a crossing with trams', 'a chat service for ten million users', 'an automatic watering system for a park', 'a voting machine that can be audited', 'a warehouse robot fleet',
        'a payment terminal that works offline', 'a file format for sheet music', 'a tsunami warning network', 'a lift control for a tower of 40 floors', 'a search engine for a newspaper archive']),
]


def turns(n):
    every = [kind.format(subjects[i]) for i in range(10) for kind, subjects in KINDS]
    if n > len(every):
        sys.exit('there are %d turns; more would repeat' % len(every))
    return every[:n]


def chat(port, messages):
    body = {'messages': messages, 'max_tokens': 700, 'temperature': 0, 'reasoning_effort': 'off'}
    r = urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions' % port, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=3600))


def drive(port, out, n):
    messages, log = [], []
    for i, turn in enumerate(turns(n)):
        messages.append({'role': 'user', 'content': turn})
        res = chat(port, messages)
        msg = res['choices'][0]['message']
        messages.append({'role': 'assistant', 'content': msg.get('content') or ''})
        t, held = res.get('timings', {}), res.get('usage', {}).get('prompt_tokens', 0)
        log.append({'timings': t, 'prompt_tokens': held})
        print('request %2d (soak): prompt %d tok (%d new, %.1f s), %d tok at %.1f t/s, drafted %d, accepted %d' % (
            i + 1, held, t.get('prompt_n', 0), t.get('prompt_ms', 0.0) / 1e3, t.get('predicted_n', 0), t.get('predicted_per_second', 0.0),
            t.get('draft_n', 0), t.get('draft_n_accepted', 0)), flush=True)
        json.dump(log, open(out, 'w'), indent=1)


# the request line, which both programs print the same
LINE = re.compile(r'request +\d+ \(\w+\): prompt (\d+) tok \((\d+) new, [\d.]+ s\), (\d+) tok at ([\d.]+) t/s, drafted (\d+), accepted (\d+)')


def grew(path):
    """A model whose replies are not sent back whole keeps a short context, and then the test says nothing about a long one."""
    asked = [(int(m[1]), int(m[2]), int(m[3])) for m in LINE.finditer(open(path).read())]
    if len(asked) < 2:
        sys.exit('fewer than two requests in %s' % path)
    last, written = asked[-1][0], sum(reply for _, _, reply in asked[:-1])
    # a whole conversation read again, where only the last turn should be new
    again = sum(new > 1000 and new > prompt // 2 for prompt, new, _ in asked[1:])
    print('%d turns, %d tokens of context at the last one, %d written before it, read again from the start: %d times' % (len(asked), last, written, again))
    if last < written // 2:
        sys.exit('the context did not grow with the replies')


def table(paths):
    """Tokens/s, time per step and tokens per step, per 8,192 tokens of context.
    Time per step is the figure to compare: tokens/s also moves with the share of drafts accepted."""
    cols = []
    for path in paths:
        bins = {}
        for m in LINE.finditer(open(path).read()):
            ctx, _, n, tps, drafted, accepted = (float(g) for g in m.groups())
            b = bins.setdefault(int(ctx) // 8192, [0.0, 0.0, 0.0, 0.0, 0])
            b[0] += n
            b[1] += n / tps
            b[2] += drafted
            b[3] += accepted
            b[4] += 1
        cols.append(bins)
    print('context tokens   ' + ''.join('%-34s' % p.split('/')[-1][:32] for p in paths))
    for k in sorted(set().union(*cols)):
        row = '%6d - %-6d  ' % (k * 8192, (k + 1) * 8192)
        for bins in cols:
            b = bins.get(k)
            # tokens per step: every step gives one token of its own and the drafts it accepts
            steps = max(b[0] - b[3], 1)
            row += '%-34s' % ('%.1f t/s, %.1f ms/step, %.2f tok/step' % (b[0] / b[1], 1e3 * b[1] / steps, b[0] / steps) if b else '-')
        print(row)


if __name__ == '__main__':
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == 'conv':
        open(a[1], 'w').write('nothink\n' + '\n<<<turn>>>\n'.join(turns(int(a[2]) if len(a) > 2 else 78)))
    elif len(a) >= 3 and a[0] == 'drive':
        drive(int(a[1]), a[2], int(a[3]) if len(a) > 3 else 78)
    elif len(a) >= 2 and a[0] == 'table':
        table(a[1:])
    elif len(a) == 2 and a[0] == 'grew':
        grew(a[1])
    else:
        sys.exit(__doc__)
