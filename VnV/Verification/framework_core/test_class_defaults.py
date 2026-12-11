# VnV/Verification/framework_core/test_class_defaults.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import importlib
import pkgutil

import RCAIDE
from RCAIDE.Framework.Core import Data

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A class declares its values in __defaults__, which Data runs for each class from the trunk to the leaf. An error
    # there used to be skipped, so the class silently lost every value after it. It is now raised, and every Data
    # class in RCAIDE must build.
    check_failing_defaults_raise()
    check_every_class_builds()
    print('test_class_defaults passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_failing_defaults_raise():
    class Broken(Data):
        def __defaults__(self):
            self.declared = 1.0
            self.missing  = name_that_does_not_exist  # noqa: F821

    try:
        Broken()
    except NameError as error:
        print(f"  a class whose defaults fail raises: {error}")
        return
    raise AssertionError('a class whose __defaults__ fails was built without an error')


def check_every_class_builds():
    for module in pkgutil.walk_packages(RCAIDE.__path__, 'RCAIDE.'):
        importlib.import_module(module.name)

    classes  = [cls for cls in all_subclasses(Data) if cls.__module__.startswith('RCAIDE')]
    failures = []
    for cls in classes:
        # the defaults alone, without the arguments a class may require in its __init__
        try:
            Data.__new__(cls)
        except Exception as error:
            failures.append(f"  {cls.__module__}.{cls.__name__}: {type(error).__name__}: {error}")
    print(f"  {len(classes)} Data classes built, {len(failures)} failed")
    assert len(failures) == 0, "Classes that cannot be built with their defaults:\n" + "\n".join(sorted(failures))
    return


def all_subclasses(cls):
    found = set()
    for subclass in cls.__subclasses__():
        found.add(subclass)
        found |= all_subclasses(subclass)
    return found


if __name__ == '__main__':
    main()
