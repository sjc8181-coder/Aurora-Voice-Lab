"""Reuse the real GPU acceptance corpus through the new project orchestration."""
import acceptance_projects
from aurora_studio.workshop import VoiceWorkshop

acceptance_projects.Projects = VoiceWorkshop

if __name__ == '__main__':
    acceptance_projects.main()
