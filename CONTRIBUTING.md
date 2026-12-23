# Contributing to AgentCrew

Thank you for your interest in contributing to AgentCrew! 🎉 We are excited to
collaborate with you and appreciate contributions of all kinds, no matter how
small. AgentCrew is a community-driven project, and your participation helps
make it better for everyone.

> **When to contribute:**
> - You found a bug and want to fix it
> - You have an idea for a feature that would benefit other users
> - You noticed documentation that could be clearer
> - You want to add tests or improve test coverage
> - You built a cool agent configuration or tool you want to share

## 🌟 Ways to Contribute

We welcome various types of contributions:

- **Bug Reports**: Help us identify and fix issues
- **Feature Requests**: Suggest new functionality or improvements
- **Code Contributions**: Fix bugs, implement features, or improve performance
- **Documentation**: Improve guides, add examples, or fix typos
- **Testing**: Write tests, report test failures, or improve test coverage
- **UI/UX Improvements**: Enhance the GUI or CLI experience
- **Agent Development**: Create new agents or improve existing ones
- **Tool Integration**: Add support for new tools and services

## 🚀 Getting Started

### Prerequisites

- Python 3.12 or higher (the offline regression check runs on Python 3.12)
- [uv](https://docs.astral.sh/uv/)
- Git
- Basic understanding of AI/LLM concepts (helpful but not required)

### Development Environment Setup

1. **Get the code:**

   ```bash
   git clone https://github.com/saigontechnology/AgentCrew.git
   cd AgentCrew
   ```

2. **Set up a Python environment:**

   ```bash
   uv sync --frozen --no-default-groups --group dev --python 3.12
   ```

   This provisions the core application and development dependencies from the
   tracked `uv.lock`, without optional extras. Initial provisioning may access
   the network; the regression tests below must not.

3. **Configure API Keys only for manual provider/integration work**
   - The offline regression check needs no provider credentials, live services,
     browser, or application startup.
   - For manual integration work, copy the example configuration and use
     test/sandbox keys when possible. Never commit credentials.

### Running Offline Regression Tests

The `Offline regression` workflow runs on every pull request and pushes to
`main` and `develop`, using Python 3.12 on Ubuntu 24.04. Its stable GitHub check
name is **`Offline regression (Python 3.12)`**. Dependency provisioning uses the
frozen tracked lock with core + dev only. Missing verification files, collection
errors, test failures, and attempted network access fail the check; nothing is
conditionally skipped.

After provisioning the environment above, run the same command as CI from the
repository root (Bash required):

```bash
bash verification/run_offline.sh
```

To reuse an already-provisioned environment elsewhere, set
`UV_PROJECT_ENVIRONMENT` to its absolute path before running the command. The
command does not sync dependencies or update `uv.lock`.

The runner clears inherited environment variables before launching pytest, uses
fresh temporary HOME/XDG/data and pytest directories, disables pytest's cache,
bytecode generation, and plugin autoload, and explicitly loads pytest-asyncio.
An audit hook installed before pytest imports blocks socket network operations
and fails the run even if a test catches the blocking exception. Local asyncio
socketpairs remain available. This is an in-process Python network guard, not an
OS sandbox for native code or child processes; keep fixtures mocked and do not
launch external programs or live services.

The single explicit offline allowlist lives in `verification/run_offline.sh`.
Do not run the deprecated `tests/` directory or discover all of `verification/`:
other verification scripts may require live services, optional dependencies, or
real user state. Review each fixture's imports and side effects before adding
its explicit path to the runner.

#### Requiring the check before merging

Adding the workflow does not itself make it mandatory. After its first run, a
repository administrator should target `main` and `develop` in **Settings →
Rules → Rulesets** (or classic branch protection under **Settings → Branches**),
enable **Require status checks to pass**, and select
**`Offline regression (Python 3.12)`** from GitHub Actions. Keep this job name
stable and avoid path filters or conditional test skips that could leave the
required check pending.

### Code Quality Checks

Before submitting your contribution, ensure your code passes quality checks:

```bash
uvx ruff check --statistics AgentCrew/ verification/
uvx ruff format --check AgentCrew/ verification/
```

Scope these commands to changed files when working alongside unrelated changes.

## 🐛 Reporting Issues

When reporting bugs, please include:

- **Clear Description**: What you expected vs. what happened
- **Steps to Reproduce**: Detailed steps to recreate the issue
- **Environment Details**: OS, Python version, AgentCrew version
- **Error Messages**: Full error traceback if available
- **Configuration**: Relevant parts of your config (remove sensitive data)

**Use our issue template when available** - it helps us understand and resolve
issues faster.

## 💡 Suggesting Features

For feature requests:

- **Check existing issues** first to avoid duplicates
- **Describe the problem** your feature would solve
- **Explain your proposed solution** with examples if possible
- **Consider alternatives** and mention any you've explored
- **Discuss impact** on existing functionality

## 🔧 Development Guidelines

### Code Style

- Follow **PEP 8** Python style guidelines
- Use meaningful variable and function names
- Keep functions focused and reasonably sized
- Add docstrings to classes and functions
- Use type hints where appropriate

### Architecture Principles

- **Modularity**: Keep components loosely coupled
- **Single Responsibility**: Each class/function should have one clear purpose
- **EventBus**: Publish events through the application-owned `EventBus` using `AppEvents` constants and normalized keyword payloads documented in `EVENT_PAYLOAD_MAP`
- **Hooks**: Register `tool.execute` hooks through the application-owned `HookRegistry`; only `before` and `after` phases are supported
- **Service-Oriented**: Follow the existing service-based architecture
- **Configuration-Driven**: Make features configurable when possible

### Adding New Features

1. **Discuss First**: For significant features, open an issue to discuss the
   approach
2. **Follow Patterns**: Study existing code patterns (agents, tools, services)
3. **Update Documentation**: Include docstrings and update relevant docs
4. **Add Tests**: Include unit tests for new functionality
5. **Update Configuration**: Add any new config options to the schema

### Working with Agents

When creating or modifying agents:

- Extend `BaseAgent` or `LocalAgent` appropriately
- Implement all required methods
- Follow the established tool registration pattern
- Add appropriate error handling
- Test with multiple LLM providers when possible

### Working with Tools

For new tools:

- Create tool definition and handler functions
- Follow the existing tool registration pattern
- Include proper input validation
- Add comprehensive error handling
- Document tool capabilities and limitations

### GUI Development

For Qt GUI improvements:

- Follow the existing component-based structure
- Maintain consistency with current styling
- Test across different screen sizes
- Ensure accessibility considerations
- Update relevant themes if adding new UI elements

## 📝 Pull Request Process

### Before Submitting

- [ ] Fork the repository and create a feature branch
- [ ] Write clear, descriptive commit messages
- [ ] Ensure the offline regression check above passes
- [ ] Update documentation if needed
- [ ] Add tests for new functionality
- [ ] Check that your changes don't break existing features

### Pull Request Guidelines

1. **Use a Clear Title**: Summarize what your PR does
2. **Describe Changes**: Explain what you changed and why
3. **Reference Issues**: Link to related issues using "Fixes #123"
4. **Add Screenshots**: For UI changes, include before/after screenshots
5. **List Breaking Changes**: Highlight any breaking changes
6. **Update Changelog**: Add entry to CHANGELOG.md if one exists

### Review Process

- PRs require review from maintainers
- Address feedback promptly and constructively
- Be patient - reviews take time, especially for complex changes
- Feel free to ask questions if feedback isn't clear

## 🧪 Testing Guidelines

### Test Coverage

- Aim for high test coverage on new code
- Include both unit tests and integration tests where appropriate
- Test error conditions and edge cases
- Mock external services (APIs, databases) in tests

### Test Organization

- Place reviewed regression fixtures under the relevant `verification/` subdirectory
- Do not add to or run the deprecated `tests/` directory
- Add offline-safe fixtures to the `verification/run_offline.sh` allowlist; keep live integration checks separate
- Mirror the source code structure in test files
- Use descriptive test names that explain what is being tested
- Group related tests in test classes

### Test Types

- **Unit Tests**: Test individual functions/methods in isolation
- **Integration Tests**: Test component interactions
- **End-to-End Tests**: Test complete workflows (use sparingly)
- **API Tests**: Test tool integrations and external service calls

## 📚 Documentation

### Types of Documentation

- **Code Documentation**: Docstrings, inline comments
- **User Documentation**: README, installation guides, tutorials
- **API Documentation**: Tool definitions, service interfaces
- **Developer Documentation**: Architecture notes, design decisions

### Documentation Standards

- Use clear, concise language
- Include code examples where helpful
- Keep documentation up-to-date with code changes
- Use proper Markdown formatting
- Include links to relevant resources

## 🤝 Community Guidelines

### Communication

- Be respectful and constructive in all interactions
- Use inclusive language
- Help newcomers get started
- Share knowledge and learn from others
- Follow our [Code of Conduct](CODE_OF_CONDUCT.md)

### Getting Help

- **GitHub Discussions**: For questions and general discussion
- **Issues**: For bug reports and feature requests
- **Discord/Slack**: For real-time chat (if available)

## 🎯 Good First Issues

Look for issues labeled:

- `good first issue`: Perfect for newcomers
- `help wanted`: We'd love community help on these
- `documentation`: Improve docs and examples
- `tests`: Add or improve test coverage

## 📋 Development Workflow

### Branching Strategy

- `main`: Stable, production-ready code
- `develop`: Integration branch for new features (if used)
- `feature/description`: Feature development branches
- `bugfix/description`: Bug fix branches
- `hotfix/description`: Critical production fixes

### Commit Messages

Use clear, descriptive commit messages:

```
feat: add support for custom LLM providers
fix: resolve memory leak in conversation manager
docs: update installation instructions for Python 3.12
test: add unit tests for clipboard service
refactor: simplify agent registration process
```

### Release Process

- Maintainers handle releases
- Follow semantic versioning (MAJOR.MINOR.PATCH)
- Update version numbers and changelog
- Create release notes with highlights

## 🔒 Security

- **Never commit sensitive data** (API keys, passwords, personal info)
- **Report security issues privately** to maintainers
- **Use environment variables** for configuration secrets
- **Follow security best practices** in code contributions

## 📄 License

By contributing to AgentCrew, you agree that your contributions will be licensed
under the same license as the project.

## 🙏 Recognition

We appreciate all contributors! Contributors will be:

- Listed in our contributors section
- Mentioned in release notes for significant contributions
- Invited to join our contributor community

---

## Questions?

Don't hesitate to ask! We're here to help you contribute successfully to
AgentCrew. You can:

- Open an issue with the `question` label
- Start a discussion in GitHub Discussions
- Reach out to maintainers directly

**Thank you for helping make AgentCrew better! 🚀** Community leaders have the
right and responsibility to remove, edit, or reject comments, commits, code,
wiki edits, issues, and other contributions
