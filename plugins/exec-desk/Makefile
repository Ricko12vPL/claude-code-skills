test:
	python3 -W error::ResourceWarning -m unittest discover -s tests
	python3 tools/build_agents.py --check

difftest:
	python3 tools/difftest.py --shell bash --count 3000 --seed local --jobs 2 --show 20
	if command -v zsh >/dev/null; then python3 tools/difftest.py --shell zsh --count 3000 --seed local --jobs 2 --show 20; fi

agents:
	python3 tools/build_agents.py

validate:
	claude plugin validate .

evals:
	claude plugin eval . --scaffold --allow-tools Bash Write Edit

.PHONY: test difftest agents validate evals
