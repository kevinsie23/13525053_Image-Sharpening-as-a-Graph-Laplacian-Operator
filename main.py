import runpy
from experiment import main, root


if __name__ == "__main__":
    main()
    runpy.run_path(str(root / "figures.py"), run_name="__main__")
    print("Results and figures saved in the results/ and figures/ folders.")
