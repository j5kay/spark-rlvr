import numpy as np
from unsloth import check_python_modules, create_locked_down_function

from app.Game import GameBoard


DBG = False



#
# RL Environment setup
# --> Execution of the model's generated game strategy to determine if acceptable
# --> Note the timelimit (5) to prevent a hung strategy
#
from typing import Callable
from unsloth import execute_with_time_limit

MAX_TIME_LIMIT=15
def _execute_strategy(strategy : Callable, game : GameBoard):
    # assert callable(strategy)
    steps = 0
    while game.state() == "ongoing":
        action = strategy(list(game.board()))
        steps += 1
        if type(action) is not str:
            return steps, "failed"
        game.do_action(action)
    return steps, game.state()

@execute_with_time_limit(MAX_TIME_LIMIT)
def execute_strategy(strategy : Callable, game : GameBoard):
    return _execute_strategy(strategy, game)



def extract_function(text):
    if DBG:
        print(f'raw text: {text}')

    if text.count("```") >= 2:
        first = text.find("```") + 3
        second = text.find("```", first)
        fx = text[first : second].strip()
        fx = fx.removeprefix("python\n")
        fx = fx[fx.find("def"):]

        if fx.startswith("def strategy(board):"):
            return fx
    
    if DBG:
        print('---> no valid "def strategy(board)" method found!')
    
    return None

def function_works(completions, **kwargs):
    scores = []
    for completion in completions:
        response = completion[0]["content"]
        function = extract_function(response)

        if function is not None:
            _, info = check_python_modules(function)

        if function is None or "error" in info:
            scores.append(-2.0)

        else:
            try:
                create_locked_down_function(function)
                scores.append(1.0)
            except:
                scores.append(-0.5)

    return scores


def no_cheating(completions, **kwargs):
    """
    Check if the function cheated since it might have imported Numpy or other functions
    """
    scores = []
    for completion in completions:
        response = completion[0]["content"]
        function = extract_function(response)

        if function is not None:
            ok, _ = check_python_modules(function)
            scores.append(1.0 if ok else -20.0) # Penalize heavily!

        else:
            scores.append(-2.0) # Hmm, already penalized in `function_works()`

    return scores



def strategy_succeeds(completions, **kwargs):
    scores = []

    # Generate a random game board with seed
    seed = np.random.randint(10000)
    num_items = len(completions)

    for (idx, completion) in enumerate(completions):
        _pre = f"[{idx+1}/{num_items}]"
        response = completion[0]["content"]
        function = extract_function(response)

        if function is None:
            print(f'\n**** {_pre} ERROR - No function.. (-2.0)')
            scores.append(-2.0) # Hmm, already penalized in `function_works()`
            continue

        print(f'\n---> {_pre} function:\n{function}')

        # ok, info = check_python_modules(function)
        # if "error" in info:
        #     print(f'{_pre} ERROR - check_modules: {info} (0)')
        #     scores.append(0)
        #     continue
        
        try:
            new_strategy = create_locked_down_function(function)

        except Exception as e:
            print(f'\n**** {_pre} ERROR - create_locked_down_fn(): {str(e)} (0)')
            scores.append(-0.5) # Hmm, already penalized in `function_works()`
            continue

        try:
            game = GameBoard(size = 6, seed = seed, target = 2048, probability_fours = 0.10)

            steps, state = execute_strategy(new_strategy, game)
            print(f"{_pre} Successful steps: {steps}, Final state: {state}")
            print(game.board().pretty())

            if state == "success":
                print(f'\n---> {_pre} Success! (+20)')
                scores.append(20.0) # Success - massively reward!
            else:
                print(f'\n---> {_pre} Function works! (+2)')
                scores.append(2.0) # Failed but function works!

        except TimeoutError as e:
            print(f"\n**** {_pre} Timeout (-1)")
            scores.append(-1.0) # Failed with timeout

        except Exception as e:
            print(f"\n**** {_pre} Exception = {str(e)} (-3)")
            scores.append(-3.0) # General failure (bad code)

    return scores


def get_reward_fns():
    return [
        function_works,
        no_cheating,
        strategy_succeeds,
    ]