test:
	python3 -W error::ResourceWarning -m unittest discover -s tests
	python3 tools/build_agents.py --check

agents:
	python3 tools/build_agents.py

validate:
	claude plugin validate .

evals:
	claude plugin eval . --scaffold --allow-tools Bash Write Edit

.PHONY: test agents validate evals
