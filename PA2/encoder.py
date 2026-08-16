#!/usr/bin/env python3
import argparse
import itertools

DECK = [(value, "H") for value in range(1, 14)] + [(value, "D") for value in range(1, 14)]


def check_sequence(hand, sequence):
    """Check if hand contains all values in the sequence."""
    hand_values = {card[0] for card in hand}
    return all(value in hand_values for value in sequence)


def calculate_max_cards(threshold):
    """Calculate maximum number of cards possible without busting."""
    k = 0
    while (k + 1) * (k + 2) < threshold:
        k += 1
    max_cards = 2 * k
    if (k + 1) ** 2 < threshold:
        max_cards += 1
    return max_cards


def enumerate_states(threshold, max_cards):
    """Enumerate all valid states and create state-to-id mapping."""
    all_states = []
    hand_to_id = {}
    
    for hand_size in range(0, max_cards + 1):
        for hand in itertools.combinations(DECK, hand_size):
            hand_sum = sum(card[0] for card in hand)
            if hand_sum < threshold:
                state_id = len(all_states)
                all_states.append(hand)
                hand_to_id[frozenset(hand)] = state_id
    
    all_states.append("terminal")
    return all_states, hand_to_id


def generate_stop_transition(state_id, hand, threshold, sequence, bonus, terminal_id):
    """Generate transition for STOP action."""
    hand_sum = sum(card[0] for card in hand)
    reward = hand_sum + (bonus if check_sequence(hand, sequence) else 0)
    print(f"transition {state_id} 27 {terminal_id} {reward} 1.0")


def generate_add_transitions(state_id, hand, threshold, hand_to_id, terminal_id):
    """Generate transitions for ADD action."""
    available_cards = [card for card in DECK if card not in hand]
    hand_sum = sum(card[0] for card in hand) if hand else 0
    
    if not available_cards:
        return
    
    draw_prob = 1.0 / len(available_cards)
    bust_count = 0
    
    for card in available_cards:
        if len(hand) == 0:
            new_hand = (card,)
            if card[0] >= threshold:
                bust_count += 1
            else:
                next_state = hand_to_id.get(frozenset(new_hand))
                print(f"transition {state_id} 0 {next_state} 0 {draw_prob}")
        else:
            new_hand = tuple(hand + (card,))
            if card[0] + hand_sum >= threshold:
                bust_count += 1
            else:
                next_state = hand_to_id.get(frozenset(new_hand))
                if next_state is not None:
                    print(f"transition {state_id} 0 {next_state} 0 {draw_prob}")
    
    if bust_count > 0:
        print(f"transition {state_id} 0 {terminal_id} 0 {draw_prob * bust_count}")


def generate_swap_transitions(state_id, hand, threshold, hand_to_id, terminal_id):
    """Generate transitions for SWAP actions."""
    available_cards = [card for card in DECK if card not in hand]
    hand_sum = sum(card[0] for card in hand)
    
    if not available_cards:
        return
    
    for card_index, card in enumerate(DECK):
        if card in hand:
            bust_count = 0
            swap_prob = 1.0 / len(available_cards)
            
            for new_card in available_cards:
                new_hand = list(hand)
                new_hand.remove(card)
                new_hand.append(new_card)
                new_sum = hand_sum - card[0] + new_card[0]
                
                if new_sum >= threshold:
                    bust_count += 1
                else:
                    next_state = hand_to_id.get(frozenset(new_hand))
                    if next_state is not None:
                        print(f"transition {state_id} {card_index + 1} {next_state} 0 {swap_prob}")
            
            if bust_count > 0:
                print(f"transition {state_id} {card_index + 1} {terminal_id} 0 {swap_prob * bust_count}")


def main():
    """Main function to generate MDP from game configuration."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--game_config")
    args = parser.parse_args()
    
    # Parse game configuration
    with open(args.game_config, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    
    threshold = int(lines[1])
    bonus = int(lines[2])
    sequence = list(map(int, lines[3].split()))
    
    # Generate state space
    max_cards = calculate_max_cards(threshold)
    all_states, hand_to_id = enumerate_states(threshold, max_cards)
    
    # Print MDP header
    num_states = len(all_states)
    num_actions = 28
    discount = 1.0
    terminal_id = len(all_states) - 1
    
    print("numStates", num_states)
    print("numActions", num_actions)
    print("end", terminal_id)
    
    # Generate transitions for all non-terminal states
    for state_id, hand in enumerate(all_states):
        if hand != "terminal":
            generate_stop_transition(state_id, hand, threshold, sequence, bonus, terminal_id)
            generate_add_transitions(state_id, hand, threshold, hand_to_id, terminal_id)
            generate_swap_transitions(state_id, hand, threshold, hand_to_id, terminal_id)
    
    # Print MDP footer
    print("mdptype episodic")
    print("discount", discount)


if __name__ == "__main__":
    main()
