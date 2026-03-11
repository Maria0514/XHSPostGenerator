from setuptools import find_packages, setup

setup(
    name="tianji-xhs-langgraph",
    version="0.1.0",
    description="LangGraph-based Xiaohongshu copywriting generator",
    author="SocialAI",
    packages=find_packages(exclude=["build", "dist"]),
    python_requires=">=3.10",
)
