# What counts as what

You see the centred square of a photo, exactly as the models do. Ask: **if somebody held this up to the
mirror, which one object are they showing?**

| ID | Yes | No |
| --- | --- | --- |
| `mug` | Any drinking cup with a handle, full or empty, tea cups included | Glasses, bowls, travel bottles, paper cups, teapots |
| `cat` | A living domestic cat, any part that is clearly a cat | Dogs, lions and other wild cats, plush toys, drawings, statues |
| `headphones` | Over-ear or on-ear, worn, held or lying down | Earbuds, headbands, headsets hidden by hair, cables alone |
| `houseplant` | A living plant in a pot or planter, also on a balcony | Garden plants, trees, cut flowers in a vase, an empty pot |
| `book` | One book or a small pile, open or closed | Notebooks, magazines, e-readers, a wall of shelves |
| `game_controller` | A handheld gamepad, wired or not | TV remotes, mice, handheld consoles, arcade sticks |

**None of these** (`unknown`) — the main subject is something else, even if a small mug sits in a corner.

**Unclear** (`ambiguous`) — two of the six compete for attention, or you cannot tell. These photos are left
out of every score, and counted.

- An object on a screen, on a poster or in a drawing is `unknown`.
- If the object is cut off by the square but still obvious, label the object.
- Judge the picture, not the teacher. If its suggestion sways you, run `distillery review --blind`.
- If two people disagree, use `ambiguous` and note the case here.
