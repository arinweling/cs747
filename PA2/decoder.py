import argparse
import itertools

DECK = [(value, "H") for value in range(1, 14)] + [(value, "D") for value in range(1, 14)]


def calculate_max_cards(threshold):
    """Calculate maximum number of cards possible without busting."""
    k = 0
    while (k + 1) * (k + 2) < threshold:
        k += 1
    max_cards = 2 * k
    if (k + 1) ** 2 < threshold:
        max_cards += 1
    return max_cards


def build_hand_mapping(threshold):
    """Build mapping from hand (as frozenset) to state ID."""
    all_states = []
    hand_to_id = {}
    max_cards = calculate_max_cards(threshold)
    
    for hand_size in range(0, max_cards + 1):
        for hand in itertools.combinations(DECK, hand_size):
            hand_sum = sum(card[0] for card in hand)
            if hand_sum < threshold:
                state_id = len(all_states)
                all_states.append(hand)
                hand_to_id[frozenset(hand)] = state_id
    
    all_states.append("terminal")
    return hand_to_id


def load_policy(policy_file):
    """Load policy from file into a dictionary."""
    policy_map = {}
    with open(policy_file, "r") as f:
        for state_id, line in enumerate(f):
            _, action = line.strip().split()
            policy_map[state_id] = int(action)
    return policy_map


def format_hand(hand):
    """Format hand as sorted string for output."""
    sorted_hand = sorted(hand, key=lambda card: (card[0], card[1]))
    return " ".join(f"{value}{suit}" for value, suit in sorted_hand)


def parse_test_hands(lines):
    """Parse test hands from game config lines."""
    test_hands = []
    for test_line in lines[5:]:
        line = test_line.rstrip("\n")
        cards = []
        
        if line.strip():
            for token in line.split():
                value = int(token[:-1])
                suit = token[-1]
                cards.append((value, suit))
        
        test_hands.append(cards)
    return test_hands


def run_automate_mode(automate_file, policy_map):
    """Run in automate mode: print all state-action pairs."""
    with open(automate_file, "r") as f:
        lines = [line.rstrip("\n") for line in f]
    
    threshold = int(lines[1])
    hand_to_id = build_hand_mapping(threshold)
    
    # Create reverse mapping
    id_to_hand = {state_id: hand for hand, state_id in hand_to_id.items() if hand != "terminal"}
    
    # Print all state-action pairs
    for state_id in sorted(id_to_hand):
        hand = id_to_hand[state_id]
        hand_str = format_hand(hand)
        action = policy_map[state_id]
        print(f"{hand_str} -> {action}")


def run_testcase_mode(testcase_file, policy_map):
    """Run in testcase mode: print actions for specific hands."""
    with open(testcase_file, "r") as f:
        lines = [line.rstrip("\n") for line in f]
    
    threshold = int(lines[1])
    hand_to_id = build_hand_mapping(threshold)
    test_hands = parse_test_hands(lines)
    
    # Print action for each test hand
    for hand in test_hands:
        state_id = hand_to_id[frozenset(hand)]
        print(policy_map[state_id])


def main():
    """Main function to decode policy and output actions."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--value_policy")
    parser.add_argument("--testcase")
    parser.add_argument("--automate")
    args = parser.parse_args()
    
    # Load policy
    policy_map = load_policy(args.value_policy)
    
    # Run appropriate mode
    if args.automate:
        run_automate_mode(args.automate, policy_map)
    else:
        run_testcase_mode(args.testcase, policy_map)


if __name__ == "__main__":
    main()